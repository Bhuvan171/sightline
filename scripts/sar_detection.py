"""Fire-detection view of the SAR results: on tiles that really have fire only, how many fires does each model find?
False alarms are not counted here (they are reported separately in the full leaderboard).

.venv/bin/python scripts/sar_detection.py [--items data/sar/items.jsonl] [--results results/sar]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/sar/items.jsonl")
    ap.add_argument("--results", default="results/sar")
    args = ap.parse_args()
    items = {it["id"]: it for it in map(json.loads, open(args.items))}
    rows = []
    for p in sorted(Path(args.results).glob("*.jsonl")):
        recs = [json.loads(l) for l in open(p)]
        s1_hit = s1_n = 0
        tp6 = tp10 = n_fires = 0
        by_stage = defaultdict(lambda: [0, 0])
        for r in recs:
            it = items.get(r["id"])
            if it is None or not it["knobs"].get("n_fires"):
                continue                      # fire tiles only
            if it["qtype"] == "S1":
                s1_n += 1
                s1_hit += r.get("pred") == "yes"
            elif it["qtype"] == "S2":
                g = r.get("grade") or {}
                n = len(it["answer"])
                n_fires += n
                tp6 += (g.get("strict") or {}).get("tp", 0)
                tp10 += (g.get("relaxed") or {}).get("tp", 0)
                st = by_stage[it["knobs"]["fire_stage"]]
                st[0] += (g.get("relaxed") or {}).get("tp", 0)
                st[1] += n
        if not s1_n:
            continue
        rows.append((p.stem, s1_hit / s1_n, tp6 / n_fires, tp10 / n_fires, n_fires,
                     {k: v[0] / v[1] for k, v in sorted(by_stage.items()) if v[1]}))
    rows.sort(key=lambda r: -r[3])
    print(f"| Model | Fire tiles flagged (S1) | Fires located @±6 | Fires located @±10 | Active @±10 | Smoldering @±10 |")
    print("|---|---|---|---|---|---|")
    for name, s1, r6, r10, n, st in rows:
        label = f"*{name}*" if name.startswith("baseline") else name
        print(f"| {label} | {100 * s1:.1f} | {100 * r6:.1f} | {100 * r10:.1f} | "
              f"{100 * st.get('active', 0):.1f} | {100 * st.get('smoldering', 0):.1f} |")
    print(f"\n({rows[0][4] if rows else 0} fires on 30 fire tiles; empty tiles and false alarms are not counted)")


if __name__ == "__main__":
    main()
