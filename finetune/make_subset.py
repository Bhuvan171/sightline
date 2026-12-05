"""Balanced fine-tuning subset of sft.jsonl (yes/no equal per view; fixed counts per question type).

.venv/bin/python -m finetune.make_subset --data data/v2/train --out data/v2/train/sft_12k.jsonl
Several --data dirs with --scale mix regions, e.g. --data data/v2/train data/v2/him_train --scale 0.6 0.5
"""
import argparse
import collections
import json
import random
from pathlib import Path

WANT = {("T1", "oblique", "yes"): 2600, ("T1", "oblique", "no"): 2600, ("T1", "topdown", "yes"): 1400,
        ("T1", "topdown", "no"): 1400, ("T2", "oblique", None): 1000, ("T2", "topdown", None): 1000,
        ("T4", "oblique", None): 2000}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--scale", type=float, nargs="+", default=None, help="per --data multiplier on WANT")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)
    out = []
    for d, sc in zip(args.data, args.scale or [1.0] * len(args.data)):
        recs = [json.loads(l) for l in open(f"{d}/sft.jsonl")]
        items = {json.loads(l)["id"]: json.loads(l) for l in open(f"{d}/items.jsonl")}
        pools = collections.defaultdict(list)
        for r in recs:
            it = items[r["id"]]
            r["image"] = str((Path(d) / "images" / r["image"]).resolve())     # absolute: dirs can be mixed
            pools[(it["qtype"], it["variant"], r["answer"] if it["qtype"] == "T1" else None)].append(r)
        for k, n in WANT.items():
            p = pools[k]
            random.shuffle(p)
            out += p[:int(n * sc)]
            print(d, k, len(p), "->", min(int(n * sc), len(p)))
    random.shuffle(out)
    open(args.out, "w").write("".join(json.dumps(r) + "\n" for r in out))
    print(len(out), "->", args.out)


if __name__ == "__main__":
    main()
