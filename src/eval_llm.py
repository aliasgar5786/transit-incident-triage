"""Run a local Hugging Face causal LM (optionally with a LoRA adapter) or a Claude model
over a split and save raw completions + parsed predictions.

Examples:
  python src/eval_llm.py --model Qwen/Qwen2.5-0.5B-Instruct --name qwen0.5b_zeroshot
  python src/eval_llm.py --model Qwen/Qwen2.5-0.5B-Instruct --adapter runs/lora --name qwen0.5b_lora
  python src/eval_llm.py --provider anthropic --model claude-haiku-4-5 --name claude_haiku
"""
import argparse
import json
import os
import time

from common import SYSTEM_PROMPT, load_jsonl, parse_output, user_prompt

FEWSHOT_IDS = None  # set via --fewshot k: first k train examples, one per category


def build_fewshot(train, k):
    seen, shots = set(), []
    for r in train:
        if r["category"] not in seen:
            seen.add(r["category"])
            shots.append(r)
        if len(shots) >= k:
            break
    return shots


def messages_for(rec, shots):
    from common import target_json
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for s in shots:
        msgs.append({"role": "user", "content": user_prompt(s["text"][:400])})
        msgs.append({"role": "assistant", "content": target_json(s)})
    msgs.append({"role": "user", "content": user_prompt(rec["text"])})
    return msgs


def run_hf(args, recs, shots):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(os.cpu_count())
    dtype = torch.bfloat16 if args.bf16 else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        model = model.merge_and_unload()
    model.to(dev).eval()
    out = []
    for i in range(0, len(recs), args.batch_size):
        batch = recs[i:i + args.batch_size]
        prompts = [tok.apply_chat_template(messages_for(r, shots), tokenize=False,
                                           add_generation_prompt=True) for r in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=64, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        dt = (time.time() - t0) / len(batch)
        for r, g in zip(batch, gen):
            raw = tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True)
            out.append((r, raw, dt))
        print(f"{i + len(batch)}/{len(recs)}", flush=True)
    return out


def run_anthropic(args, recs, shots):
    import anthropic
    client = anthropic.Anthropic()
    out = []
    for r in recs:
        msgs = messages_for(r, shots)
        t0 = time.time()
        resp = client.messages.create(model=args.model, max_tokens=60, system=msgs[0]["content"],
                                      messages=msgs[1:])
        raw = "".join(b.text for b in resp.content if b.type == "text")
        out.append((r, raw, time.time() - t0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="hf", choices=["hf", "anthropic"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--splits", default="test,test_natural")
    ap.add_argument("--fewshot", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="results/preds")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    shots = build_fewshot(load_jsonl(f"{args.data_dir}/train.jsonl"), args.fewshot) if args.fewshot else []
    for split in args.splits.split(","):
        recs = load_jsonl(f"{args.data_dir}/{split}.jsonl")
        if args.limit:
            recs = recs[:args.limit]
        res = run_hf(args, recs, shots) if args.provider == "hf" else run_anthropic(args, recs, shots)
        with open(f"{args.out_dir}/{args.name}__{split}.jsonl", "w") as f:
            for r, raw, dt in res:
                p = parse_output(raw)
                p.update(raw=raw, latency_s=dt)
                f.write(json.dumps({"id": r["incident_number"], "gold": {k: r[k] for k in
                        ["category", "injury", "fatality"]}, "pred": p}) + "\n")


if __name__ == "__main__":
    main()
