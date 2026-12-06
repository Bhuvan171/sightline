"""Markdown SAR leaderboard (for the README) from results/sar/*.jsonl.

.venv/bin/python scripts/sar_table.py [--items data/sar/items.jsonl] [--results results/sar]
"""
import argparse
import json
from pathlib import Path

from sightline.sar_metrics import summarize_model


def f(v, pct=True):
    if v is None:
        return "–"
    return f"{100 * v:.1f}" if pct else f"{v:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/sar/items.jsonl")
    ap.add_argument("--results", default="results/sar")
    args = ap.parse_args()
    items = {it["id"]: it for it in map(json.loads, open(args.items))}
    rows = []
    for p in sorted(Path(args.results).glob("*.jsonl")):
        recs = [json.loads(l) for l in open(p)]
        if recs:
            rows.append((p.stem, summarize_model(items, recs)))
    rows.sort(key=lambda r: -(r[1]["s2_f1_strict"] or 0))
    print("| Model | S2 F1 @±6 | S2 F1 @±10 | S2 recall @±6 | S1 acc | Empty-tile FPR | S3 MAE | Twin pair both right | "
          "Cross-task consistency |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, s in rows:
        label = f"*{name}*" if name.startswith("baseline") else name
        print(f"| {label} | {f(s['s2_f1_strict'])} | {f(s['s2_f1_relaxed'])} | {f(s['s2_recall_strict'])} | "
              f"{f(s['s1_acc'])} | {f(s['s1_empty_fpr'])} | {f(s['s3_mae'], False)} | {f(s['s2_twin_both_ok'])} | "
              f"{f(s['cross_task_consistency'])} |")
    print("\nS2 F1 @±6 by setting:")
    for name, s in rows:
        b = s["breakdowns"]
        print(name, {k: {kk: f(vv) for kk, vv in v.items()} for k, v in b.items()},
              "distractor share of FPs", f(s["s2_distractor_fp_share"]), "S3 bias", f(s["s3_bias"], False))


if __name__ == "__main__":
    main()
