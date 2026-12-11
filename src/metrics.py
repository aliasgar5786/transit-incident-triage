"""Compute the benchmark table from saved predictions.

Metrics per system & split:
  * category accuracy and macro-F1 (with 95% bootstrap CIs)
  * injury / fatality F1, exact match of the full JSON record
  * schema-valid JSON rate, mean latency per report
  * paired bootstrap: fine-tuned vs every other system (macro-F1 difference)
Also writes per-class F1, a confusion matrix for the best system and charts.
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from common import LABELS


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def core(rows, idx=None):
    if idx is not None:
        rows = [rows[i] for i in idx]
    g = [r["gold"]["category"] for r in rows]
    p = [r["pred"]["category"] for r in rows]
    return accuracy_score(g, p), f1_score(g, p, labels=LABELS, average="macro", zero_division=0)


def bootstrap(rows, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(rows)
    accs, f1s = [], []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        a, f = core(rows, idx)
        accs.append(a); f1s.append(f)
    return np.percentile(accs, [2.5, 97.5]), np.percentile(f1s, [2.5, 97.5])


def exact(rows, idx=None):
    if idx is not None:
        rows = [rows[i] for i in idx]
    return float(np.mean([r["gold"] == {k: r["pred"][k] for k in ("category", "injury", "fatality")}
                          for r in rows]))


def paired_diff(a_rows, b_rows, B=1000, seed=0, fn=None):
    """Mean diff and P(metric(a) <= metric(b)) under paired bootstrap; rows aligned by id."""
    fn = fn or (lambda rows, idx: core(rows, idx)[1])
    bm = {r["id"]: r for r in b_rows}
    a_rows = [r for r in a_rows if r["id"] in bm]
    b_rows = [bm[r["id"]] for r in a_rows]
    rng = np.random.default_rng(seed)
    n, worse = len(a_rows), 0
    diffs = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        d = fn(a_rows, idx) - fn(b_rows, idx)
        diffs.append(d)
        worse += d <= 0
    return float(np.mean(diffs)), worse / B


def summarize(rows):
    acc, mf1 = core(rows)
    (alo, ahi), (flo, fhi) = bootstrap(rows)
    gi = [r["gold"]["injury"] for r in rows]; pi = [r["pred"]["injury"] for r in rows]
    gf = [r["gold"]["fatality"] for r in rows]; pf = [r["pred"]["fatality"] for r in rows]
    exact = np.mean([r["gold"]["category"] == r["pred"]["category"] and
                     r["gold"]["injury"] == r["pred"]["injury"] and
                     r["gold"]["fatality"] == r["pred"]["fatality"] for r in rows])
    return {
        "n": len(rows), "accuracy": acc, "accuracy_ci": [alo, ahi],
        "macro_f1": mf1, "macro_f1_ci": [flo, fhi],
        "injury_f1": f1_score(gi, pi, zero_division=0),
        "fatality_f1": f1_score(gf, pf, zero_division=0),
        "exact_match": float(exact),
        "valid_json": float(np.mean([r["pred"].get("valid_json", False) for r in rows])),
        "latency_s": float(np.mean([r["pred"].get("latency_s", 0.0) for r in rows])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", default="results/preds")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--ref", default="qwen2.5-0.5b_lora", help="system to compare against others")
    a = ap.parse_args()

    preds = defaultdict(dict)
    for p in sorted(glob.glob(f"{a.pred_dir}/*.jsonl")):
        name, split = os.path.basename(p)[:-6].split("__")
        preds[split][name] = load(p)

    report = {}
    for split, systems in preds.items():
        report[split] = {}
        for name, rows in systems.items():
            s = summarize(rows)
            if a.ref in systems and name != a.ref:
                s["ref_minus_this_macro_f1"], s["p_ref_not_better"] = paired_diff(systems[a.ref], rows)
                s["ref_minus_this_exact"], s["p_ref_not_better_exact"] = paired_diff(systems[a.ref], rows, fn=exact)
            g = [r["gold"]["category"] for r in rows]; pr = [r["pred"]["category"] for r in rows]
            s["per_class_f1"] = dict(zip(LABELS, f1_score(g, pr, labels=LABELS, average=None,
                                                          zero_division=0).round(3).tolist()))
            report[split][name] = s
    with open(f"{a.out_dir}/metrics.json", "w") as f:
        json.dump(report, f, indent=2, default=float)

    # Markdown table
    lines = []
    for split in ["test", "test_natural"]:
        if split not in report:
            continue
        lines.append(f"\n### {split}  (n={next(iter(report[split].values()))['n']})\n")
        lines.append("| System | Accuracy | Macro-F1 [95% CI] | Injury F1 | Fatality F1 | Exact match | Valid JSON | Latency/report |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for name, s in sorted(report[split].items(), key=lambda kv: kv[1]["macro_f1"]):
            lines.append(f"| {name} | {s['accuracy']:.3f} | {s['macro_f1']:.3f} [{s['macro_f1_ci'][0]:.3f}-{s['macro_f1_ci'][1]:.3f}] "
                         f"| {s['injury_f1']:.3f} | {s['fatality_f1']:.3f} | {s['exact_match']:.3f} "
                         f"| {s['valid_json']:.1%} | {s['latency_s']*1000:.0f} ms |")
    md = "\n".join(lines)
    with open(f"{a.out_dir}/results_table.md", "w") as f:
        f.write(md + "\n")
    print(md)

    # Per-class table + confusion matrix for ref on test
    if "test" in report and a.ref in preds["test"]:
        rows = preds["test"][a.ref]
        cm = confusion_matrix([r["gold"]["category"] for r in rows],
                              [r["pred"]["category"] for r in rows], labels=LABELS)
        np.savetxt(f"{a.out_dir}/confusion_{a.ref}.csv", cm, fmt="%d", delimiter=",",
                   header=",".join(LABELS))
        names = sorted(report["test"], key=lambda n: report["test"][n]["macro_f1"])
        pc = ["| Class | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for lab in LABELS:
            pc.append(f"| {lab} | " + " | ".join(f"{report['test'][n]['per_class_f1'][lab]:.2f}" for n in names) + " |")
        with open(f"{a.out_dir}/per_class_f1.md", "w") as f:
            f.write("\n".join(pc) + "\n")
        plot(report, cm, a)


def plot(report, cm, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(f"{a.out_dir}/figures", exist_ok=True)
    t = report["test"]
    names = sorted(t, key=lambda n: t[n]["exact_match"])
    colors = ["#2a6fdb" if n == a.ref else "#9aa5b1" for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.5 * len(names) + 1.4), sharey=True)
    vals = [t[n]["macro_f1"] for n in names]
    err = [[v - t[n]["macro_f1_ci"][0] for n, v in zip(names, vals)],
           [t[n]["macro_f1_ci"][1] - v for n, v in zip(names, vals)]]
    axes[0].barh(names, vals, xerr=err, color=colors, capsize=3)
    axes[0].set_xlabel("Category macro-F1 (95% bootstrap CI)")
    axes[1].barh(names, [t[n]["exact_match"] for n in names], color=colors)
    axes[1].set_xlabel("Full-record exact match (category + injury + fatality)")
    for ax in axes:
        ax.set_xlim(0, 1); ax.spines[["top", "right"]].set_visible(False)
    for i, n in enumerate(names):
        axes[1].text(t[n]["exact_match"] + 0.01, i, f"{t[n]['exact_match']:.3f}", va="center", fontsize=8)
    fig.suptitle("2026 held-out test, 580 real NTD incident reports", fontsize=11)
    fig.tight_layout(); fig.savefig(f"{a.out_dir}/figures/macro_f1.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(LABELS)), LABELS, fontsize=8)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Gold")
    ax.set_title(f"Confusion matrix: {a.ref} (2026 test)")
    fig.tight_layout(); fig.savefig(f"{a.out_dir}/figures/confusion_matrix.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
