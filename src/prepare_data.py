"""Download and prepare the FTA National Transit Database (NTD) Major Safety & Security
Events dataset into train / val / test splits for incident-report triage.

Source: https://data.transportation.gov/d/9ivb-8ae9  (US DOT open data, public domain)

Split design (temporal, to mimic deployment):
  * train : incidents reported in 2023-2024 and Jan-Jun 2025
  * val   : incidents reported in Jul-Dec 2025
  * test  : incidents reported in 2026 (strictly after all training data)

Class balance: the raw data is ~68% "Non-Rail Collision", so train/val/test are
sampled with a per-class cap. We also save an un-capped "natural" test sample to
report performance on the real-world class mix.
"""
import argparse
import json
import os
import urllib.request

import pandas as pd

API = "https://data.transportation.gov/resource/9ivb-8ae9.csv"
COLS = ("incident_number,year,incident_date,agency,mode_name,rail_bus_ferry,"
        "incident_description,event_type,event_type_group,total_injuries,"
        "total_fatalities,intentional_y_n,location_type")

# Collapse 40+ NTD event types into an 11-class operational triage taxonomy.
TAXONOMY = {
    "Non-Rail Collision": "non_rail_collision",
    "Ferry Boat Collision": "non_rail_collision",
    "Rail Collision": "rail_collision",
    "Main Line Derailment": "derailment",
    "Yard Derailment": "derailment",
    "Non Rail Fire": "fire",
    "Rail Fire": "fire",
    "Ferry Boat Fire": "fire",
    "Arson": "fire",
    "Physical Assault on an Operator": "assault_on_worker",
    "Physical Assault on Other Transit Worker": "assault_on_worker",
    "Non-Physical Assault on an Operator": "assault_on_worker",
    "Non-Physical Assault on Other Transit Worker": "assault_on_worker",
    "Assault not against Transit Worker": "assault_on_public",
    "Rape": "assault_on_public",
    "Robbery": "robbery_theft",
    "Burglary": "robbery_theft",
    "Larceny / Theft": "robbery_theft",
    "Motor Vehicle Theft": "robbery_theft",
    "Suicide": "self_harm",
    "Attempted Suicide": "self_harm",
    "Homicide": "homicide",
    "Homicide not against Transit Worker": "homicide",
    "Physical Homicide on an Operator": "homicide",
    "Physical Homicide on Other Transit Worker": "homicide",
    "Bomb Threat": "security_threat",
    "Suspicious package": "security_threat",
    "Chemical / Biological / Nuclear / Radiological": "security_threat",
    "Hijacking": "security_threat",
    "Cyber": "security_threat",
    "Other": "other",
    "Vandalism": "other",
    "Flood": "other", "Tornado": "other", "Lightning": "other", "Hurricane": "other",
    "Earthquake": "other", "Ice Storm": "other", "Snow Storm": "other",
    "Other High Winds": "other",
    "Non-Rail Hazardous Material Spill": "other",
    "Rail Hazardous Material Spill": "other",
    # "Assault" (generic, 2023 only) is dropped: it is ambiguous between worker/public.
}
LABELS = sorted(set(TAXONOMY.values()))
MAX_CHARS = 1000


def download(raw_dir, years):
    os.makedirs(raw_dir, exist_ok=True)
    frames = []
    for y in years:
        path = os.path.join(raw_dir, f"ntd_{y}.csv")
        if not os.path.exists(path):
            url = f"{API}?$select={COLS}&$where=year='{y}'&$limit=50000"
            urllib.request.urlretrieve(url.replace(" ", "%20"), path)
        frames.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True)


def clean(df):
    df = df.copy()
    df["category"] = df["event_type"].map(TAXONOMY)
    df = df.dropna(subset=["category", "incident_description"])
    t = df["incident_description"].astype(str)
    t = t.str.replace(r"<\s*REDACTED\s*>", "[REDACTED]", regex=True)
    t = t.str.replace(r"\s+", " ", regex=True).str.strip().str.slice(0, MAX_CHARS)
    df["text"] = t
    df = df[df["text"].str.len() >= 30]
    df["injury"] = pd.to_numeric(df["total_injuries"], errors="coerce").fillna(0) > 0
    df["fatality"] = pd.to_numeric(df["total_fatalities"], errors="coerce").fillna(0) > 0
    df["date"] = pd.to_datetime(df["incident_date"], errors="coerce")
    df = df.drop_duplicates(subset=["text"])
    return df


def cap(df, n, seed):
    parts = [g.sample(min(len(g), n), random_state=seed) for _, g in df.groupby("category")]
    return pd.concat(parts).sample(frac=1, random_state=seed)


def to_records(df):
    keep = ["incident_number", "date", "agency", "mode_name", "event_type",
            "category", "injury", "fatality", "text"]
    out = df[keep].copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out.to_dict(orient="records")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", default="data/raw")
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--train_cap", type=int, default=300)
    ap.add_argument("--val_cap", type=int, default=25)
    ap.add_argument("--test_cap", type=int, default=60)
    ap.add_argument("--natural_n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    df = clean(download(a.raw_dir, [2023, 2024, 2025, 2026]))
    train_pool = df[df["date"] < "2025-07-01"]
    val_pool = df[(df["date"] >= "2025-07-01") & (df["date"] < "2026-01-01")]
    test_pool = df[df["date"] >= "2026-01-01"]

    splits = {
        "train": cap(train_pool, a.train_cap, a.seed),
        "val": cap(val_pool, a.val_cap, a.seed),
        "test": cap(test_pool, a.test_cap, a.seed),
    }
    rest = test_pool.drop(splits["test"].index)
    splits["test_natural"] = rest.sample(min(a.natural_n, len(rest)), random_state=a.seed)

    stats = {"labels": LABELS, "source": "NTD Major Safety & Security Events (9ivb-8ae9)"}
    for name, s in splits.items():
        with open(os.path.join(a.out_dir, f"{name}.jsonl"), "w") as f:
            for r in to_records(s):
                f.write(json.dumps(r) + "\n")
        stats[name] = {"n": len(s), "by_category": s["category"].value_counts().to_dict(),
                       "injury_rate": round(float(s["injury"].mean()), 3),
                       "fatality_rate": round(float(s["fatality"].mean()), 3)}
    with open(os.path.join(a.out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: v["n"] for k, v in stats.items() if isinstance(v, dict)}, indent=1))


if __name__ == "__main__":
    main()
