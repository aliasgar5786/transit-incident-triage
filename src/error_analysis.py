"""Qualitative error analysis: top confusions of the fine-tuned model, with example reports,
and where the fine-tuned LLM and the TF-IDF baseline disagree."""
import argparse
import json
from collections import Counter

from common import load_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="qwen2.5-0.5b_lora")
    ap.add_argument("--other", default="tfidf_logreg")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()

    texts = {r["incident_number"]: r for r in load_jsonl(f"data/{a.split}.jsonl")}
    ref = {r["id"]: r for r in load_jsonl(f"results/preds/{a.ref}__{a.split}.jsonl")}
    oth = {r["id"]: r for r in load_jsonl(f"results/preds/{a.other}__{a.split}.jsonl")}

    def short(t, n=260):
        return (t[:n] + "...") if len(t) > n else t

    out = [f"# Error analysis: `{a.ref}` on `{a.split}`\n"]
    errs = [(r["gold"]["category"], r["pred"]["category"], i) for i, r in ref.items()
            if r["gold"]["category"] != r["pred"]["category"]]
    out.append(f"{len(errs)} category errors out of {len(ref)} reports.\n")
    out.append("## Most frequent confusions (gold → predicted)\n")
    for (g, p), c in Counter((g, p) for g, p, _ in errs).most_common(6):
        out.append(f"### {g} → {p}  ({c})\n")
        for gg, pp, i in [e for e in errs if e[0] == g and e[1] == p][:2]:
            out.append(f"- *{texts[i]['event_type']}*: {short(texts[i]['text'])}\n")

    both = [i for i in ref if i in oth]
    llm_only = [i for i in both if ref[i]["pred"]["category"] == ref[i]["gold"]["category"]
                and oth[i]["pred"]["category"] != oth[i]["gold"]["category"]]
    oth_only = [i for i in both if ref[i]["pred"]["category"] != ref[i]["gold"]["category"]
                and oth[i]["pred"]["category"] == oth[i]["gold"]["category"]]
    out.append(f"\n## Disagreements with `{a.other}`\n")
    out.append(f"- Fine-tuned LLM right, {a.other} wrong: **{len(llm_only)}**")
    out.append(f"- {a.other} right, fine-tuned LLM wrong: **{len(oth_only)}**\n")
    out.append(f"### Examples the LLM gets right and {a.other} misses\n")
    for i in llm_only[:5]:
        out.append(f"- gold `{ref[i]['gold']['category']}`, {a.other} said `{oth[i]['pred']['category']}`: "
                   f"{short(texts[i]['text'], 220)}\n")
    out.append(f"### Examples {a.other} gets right and the LLM misses\n")
    for i in oth_only[:5]:
        out.append(f"- gold `{ref[i]['gold']['category']}`, LLM said `{ref[i]['pred']['category']}`: "
                   f"{short(texts[i]['text'], 220)}\n")

    # Label noise check: how often does the gold label look wrong? (flag for manual review)
    with open("results/error_analysis.md", "w") as f:
        f.write("\n".join(out))
    print("\n".join(out[:12]))


if __name__ == "__main__":
    main()
