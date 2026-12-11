"""LoRA supervised fine-tuning of a small instruct model for incident triage.

Loss is computed only on the assistant's JSON answer (prompt tokens are masked).
Runs on CPU (bf16 autocast) or GPU. Tested on a 4-core Xeon with AMX in ~1 hour.

  python src/train_lora.py --model Qwen/Qwen2.5-0.5B-Instruct --out runs/qwen0.5b-lora
"""
import argparse
import json
import math
import os
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from common import SYSTEM_PROMPT, load_jsonl, target_json, user_prompt


def encode(tok, rec, max_len):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt(rec["text"])}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    answer = target_json(rec) + tok.eos_token
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer, add_special_tokens=False)["input_ids"]
    p_ids = p_ids[-(max_len - len(a_ids)):]  # truncate from the left of the prompt if needed
    return p_ids + a_ids, [-100] * len(p_ids) + a_ids


def collate(batch, pad_id):
    L = max(len(x) for x, _ in batch)
    ids = torch.full((len(batch), L), pad_id)
    labels = torch.full((len(batch), L), -100)
    attn = torch.zeros((len(batch), L), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x)
        labels[i, :len(y)] = torch.tensor(y)
        attn[i, :len(x)] = 1
    return ids, attn, labels


@torch.no_grad()
def eval_loss(model, data, bs, pad_id, dev="cpu"):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(data), bs):
        ids, attn, lab = (t.to(dev) for t in collate(data[i:i + bs], pad_id))
        with torch.autocast(dev, dtype=torch.bfloat16):
            tot += model(input_ids=ids, attention_mask=attn, labels=lab).loss.item() * len(ids)
        n += len(ids)
    model.train()
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default="runs/qwen0.5b-lora")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=8, help="effective batch size")
    ap.add_argument("--micro_bs", type=int, default=4, help="per-forward batch (memory)")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)
    torch.set_num_threads(os.cpu_count())
    os.makedirs(a.out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a.model)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(dev)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=a.r, lora_alpha=a.alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    train = [encode(tok, r, a.max_len) for r in load_jsonl("data/train.jsonl")]
    val = [encode(tok, r, a.max_len) for r in load_jsonl("data/val.jsonl")]
    # length-bucketed batches -> less padding on CPU
    order = sorted(range(len(train)), key=lambda i: len(train[i][0]))
    batches = [order[i:i + a.bs] for i in range(0, len(order), a.bs)]
    steps = math.ceil(len(batches) * a.epochs)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)
    run = None
    if a.wandb:
        import wandb
        run = wandb.init(project="transit-triage", config=vars(a))

    log = []
    model.train()
    step, t0 = 0, time.time()
    while step < steps:
        random.shuffle(batches)
        for b in batches:
            if step >= steps:
                break
            chunks = [b[j:j + a.micro_bs] for j in range(0, len(b), a.micro_bs)]
            loss_val = 0.0
            for c in chunks:
                ids, attn, lab = (t.to(dev) for t in collate([train[i] for i in c], tok.pad_token_id))
                with torch.autocast(dev, dtype=torch.bfloat16):
                    loss = model(input_ids=ids, attention_mask=attn, labels=lab).loss * len(c) / len(b)
                loss.backward()
                loss_val += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            rec = {"step": step, "loss": loss_val, "lr": sched.get_last_lr()[0],
                   "elapsed_s": round(time.time() - t0, 1)}
            if step % 50 == 0 or step == steps:
                rec["val_loss"] = eval_loss(model, val, a.micro_bs, tok.pad_token_id, dev)
            log.append(rec)
            if run:
                run.log(rec)
            if step % 100 == 0:
                model.save_pretrained(os.path.join(a.out, f"checkpoint-{step}"))
            if step % 10 == 0 or "val_loss" in rec:
                print(json.dumps(rec), flush=True)

    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    with open(os.path.join(a.out, "train_log.jsonl"), "w") as f:
        for r in log:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(a.out, "train_config.json"), "w") as f:
        json.dump({**vars(a), "steps": steps, "train_examples": len(train),
                   "wall_clock_s": round(time.time() - t0, 1)}, f, indent=2)


if __name__ == "__main__":
    main()
