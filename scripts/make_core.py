"""Fixed core subset of a split for the full model panel (same items for every model).

.venv/bin/python scripts/make_core.py --split nl_test [--seed 0]
Keeps every balanced oblique T1 item, samples the other sets with their balance preserved, and keeps whole
probe groups (twin pairs, ladders, symmetry pairs with their partner).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SIZES = {("T1", "topdown"): 400, ("T1", "text"): 400, ("T2", "oblique"): 150, ("T2", "topdown"): 150,
         ("T4", "oblique"): 300}
GROUPS = {"twin_alt": 200, "ladder": 60, "sym": 200}


def stratified(items, n, rng, key):
    by = defaultdict(list)
    for it in items:
        by[key(it)].append(it)
    per = max(1, n // max(1, len(by)))
    out = []
    for k in sorted(by):
        lst = by[k]
        out += [lst[i] for i in sorted(rng.permutation(len(lst))[:per])]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--data", default="data/v2")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    path = Path(args.data) / args.split
    items = [json.loads(l) for l in open(path / "items.jsonl")]
    by_id = {it["id"]: it for it in items}
    core = [it for it in items if it["main"] and it["qtype"] == "T1" and it["variant"] == "oblique"]
    for (q, v), n in SIZES.items():
        pool = [it for it in items if it["main"] and it["qtype"] == q and it["variant"] == v]
        med = np.median([it["knobs"]["dist"] for it in pool]) if pool else 0
        core += stratified(pool, n, rng, key=lambda it: (it["answer"], it["knobs"]["dist"] < med) if q == "T1"
                           else it["answer"])
    for probe, n in GROUPS.items():
        groups = defaultdict(list)
        for it in items:
            if it["probe"] == probe:
                groups[it["probe_group"]].append(it)
        names = sorted(groups)
        for g in [names[i] for i in sorted(rng.permutation(len(names))[:n])]:
            core += groups[g]
            if probe == "sym" and g in by_id:
                core.append(by_id[g])
    seen, out = set(), []
    for it in core:
        if it["id"] not in seen:
            seen.add(it["id"])
            out.append(it)
    (path / "core.jsonl").write_text("".join(json.dumps(it) + "\n" for it in sorted(out, key=lambda i: i["id"])))
    print(f"{args.split}: core {len(out)} items")
    # small core for slow (thinking) models: a balanced slice of the core
    small = []
    obl = defaultdict(list)
    for it in out:
        if it["main"] and it["qtype"] == "T1" and it["variant"] == "oblique":
            obl[(int(it["knobs"]["theta"] // 45.0001), it["answer"], it["knobs"]["cam_vis"])].append(it)
    for k in sorted(obl):
        lst = obl[k]
        small += [lst[i] for i in sorted(rng.permutation(len(lst))[:30])]
    text = [it for it in out if it["main"] and it["qtype"] == "T1" and it["variant"] == "text"]
    small += [text[i] for i in sorted(rng.permutation(len(text))[:80])]
    for probe, n in (("twin_alt", 40), ("ladder", 15)):
        groups = defaultdict(list)
        for it in out:
            if it["probe"] == probe:
                groups[it["probe_group"]].append(it)
        names = sorted(groups)
        for g in [names[i] for i in sorted(rng.permutation(len(names))[:n])]:
            small += groups[g]
    (path / "core_small.jsonl").write_text("".join(json.dumps(it) + "\n" for it in sorted(small, key=lambda i: i["id"])))
    print(f"{args.split}: core_small {len(small)} items")


if __name__ == "__main__":
    main()
