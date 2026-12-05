"""Non-model baselines written as result files, so metrics treat them like models.

python -m sightline.baselines --items data/v2/nl_test/items.jsonl --out-dir results/v2/nl_test
- random: uniform over the answer options
- majority: most common answer per (qtype, variant) in this split
- camera: answers what the CAMERA sees (oblique T1 only; the egocentric shortcut)
- nearest: "yes" iff the target is closer to the drone than the split's median (T1)
- highest: "yes" iff the drone is higher than the split's median (T1)
Also prints the text-only shortcut probe: k-fold logistic regression on the question text.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

OPTIONS = {"T1": ["yes", "no"], "T4": ["30 m", "60 m", "90 m", "120 m", "none"]}


def _t2_options():
    out = ["none"]
    for m in range(1, 16):
        out.append(", ".join(c for i, c in enumerate("ABCD") if m >> i & 1))
    return out


OPTIONS["T2"] = _t2_options()


def baseline_preds(items: list[dict], seed: int = 0) -> dict[str, dict[str, str | None]]:
    rng = np.random.default_rng(seed)
    maj = {}
    for key in {(it["qtype"], it["variant"]) for it in items}:
        maj[key] = Counter(it["answer"] for it in items if (it["qtype"], it["variant"]) == key).most_common(1)[0][0]
    t1 = [it for it in items if it["qtype"] == "T1"]
    med_d = float(np.median([it["knobs"]["dist"] for it in t1])) if t1 else 0
    med_a = float(np.median([it["knobs"]["agl"] for it in t1])) if t1 else 0
    out = {k: {} for k in ("random", "majority", "camera", "nearest", "highest")}
    for it in items:
        q, i = it["qtype"], it["id"]
        out["random"][i] = OPTIONS[q][int(rng.integers(len(OPTIONS[q])))]
        out["majority"][i] = maj[(q, it["variant"])]
        if q == "T1":
            cv = it["knobs"].get("cam_vis")
            out["camera"][i] = None if cv is None else ("yes" if cv else "no")
            out["nearest"][i] = "yes" if it["knobs"]["dist"] < med_d else "no"
            out["highest"][i] = "yes" if it["knobs"]["agl"] > med_a else "no"
    return out


def text_shortcut_probe(items: list[dict], k: int = 5, seed: int = 0) -> float:
    """Accuracy of a classifier that sees only the question text (k-fold, grouped by scene)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.pipeline import make_pipeline

    d = [it for it in items if it["qtype"] == "T1" and it.get("main") and it["variant"] != "text"]
    if len(d) < 50:
        return float("nan")
    x = [it["question"] for it in d]
    y = [it["answer"] for it in d]
    groups = [it["scene_id"] for it in d]
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=1), LogisticRegression(max_iter=2000))
    return float(cross_val_score(pipe, x, y, groups=groups, cv=GroupKFold(k)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    items = [json.loads(l) for l in open(args.items)]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, preds in baseline_preds(items).items():
        with open(out / f"baseline-{name}.jsonl", "w") as f:
            for it in items:
                if it["id"] in preds:
                    p = preds[it["id"]]
                    f.write(json.dumps(dict(id=it["id"], model=f"baseline:{name}", blind=False, raw="", pred=p,
                                            correct=p == it["answer"], answer=it["answer"])) + "\n")
    print(f"text-only shortcut probe (T1, 5-fold by scene): {text_shortcut_probe(items):.3f}")


if __name__ == "__main__":
    main()
