"""Classical baselines: majority class and TF-IDF + logistic regression.
Writes predictions in the same format as the LLM evaluator so metrics are computed identically."""
import argparse
import json
import os
import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from common import load_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="results/preds")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    train = load_jsonl(f"{a.data_dir}/train.jsonl")
    X = [r["text"] for r in train]

    def clf():
        return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                             LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced"))

    cat_m = clf().fit(X, [r["category"] for r in train])
    inj_m = clf().fit(X, [r["injury"] for r in train])
    fat_m = clf().fit(X, [r["fatality"] for r in train])

    for split in ["test", "test_natural"]:
        recs = load_jsonl(f"{a.data_dir}/{split}.jsonl")
        T = [r["text"] for r in recs]
        t0 = time.time()
        cats, injs, fats = cat_m.predict(T), inj_m.predict(T), fat_m.predict(T)
        dt = (time.time() - t0) / len(T)
        for name, pred_fn in [
            ("majority", lambda i: {"category": "non_rail_collision", "injury": True, "fatality": False}),
            ("tfidf_logreg", lambda i: {"category": str(cats[i]), "injury": bool(injs[i]),
                                        "fatality": bool(fats[i])}),
        ]:
            with open(f"{a.out_dir}/{name}__{split}.jsonl", "w") as f:
                for i, r in enumerate(recs):
                    p = pred_fn(i)
                    p.update(valid_json=True, raw="", latency_s=dt if name != "majority" else 0.0)
                    f.write(json.dumps({"id": r["incident_number"], "gold": {k: r[k] for k in
                            ["category", "injury", "fatality"]}, "pred": p}) + "\n")
    print("done")


if __name__ == "__main__":
    main()
