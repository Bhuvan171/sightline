"""Answer parsing, Hungarian tolerance matching, cross-task consistency, baselines, and metrics for SightLine SAR.

python -m sightline.sar_metrics --items data/sar/items.jsonl --out-dir results/sar
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from sightline.sar_synth import px_to_map


def _extract_answer_tail(text: str) -> str | None:
    if not text:
        return None
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    clean = text.replace("*", "").replace("`", "").strip()
    hits = re.findall(r"answer\s*[:：]\s*([^\n]*)", clean, flags=re.IGNORECASE)
    if hits:
        val = hits[-1].strip()
        if val:
            return val
    # Handle "Answer:\n<value>"
    m = re.search(r"answer\s*[:：]\s*\n+\s*([^\n]+)", clean, flags=re.IGNORECASE)
    return m.group(1).strip() if m else None


def parse_sar_answer(qtype: str, text: str):
    """Parse S1 (yes/no), S2 (list of [x, y] or []), or S3 (int) from LLM output; None if unparseable."""
    tail = _extract_answer_tail(text or "")
    if tail is None:
        return None
    low = tail.lower().strip(" .!\"'")

    if qtype == "S1":
        m = re.match(r"^(yes|no)\b", low)
        return m.group(1) if m else None

    if qtype == "S2":
        if re.match(r"^(none|no\s+one|nobody|zero|0)\b", low) or low in ("[]", "none"):
            return []
        pairs = re.findall(r"[\(\[]?\s*(-?\d+(?:\.\d+)?)\s*[,;]\s*(-?\d+(?:\.\d+)?)\s*[\)\]]?", tail)
        pts = []
        for xs, ys in pairs:
            x, y = float(xs), float(ys)
            if 0.0 <= x <= 100.0 and 0.0 <= y <= 100.0:
                pts.append([round(x, 2), round(y, 2)])
        return pts if pts else None

    if qtype == "S3":
        if re.match(r"^(none|zero)\b", low):
            return 0
        m = re.search(r"\b(\d+)\b", low)
        return int(m.group(1)) if m else None

    raise ValueError(f"Unknown qtype: {qtype}")


def match_points(
    preds: list[list[float]] | list[tuple[float, float]] | None,
    truths: list[list[float]] | list[tuple[float, float]],
    tol: float = 6.0,
    distractors: list[list[float]] | None = None,
) -> dict:
    """Optimal 1-to-1 Hungarian bipartite matching between predicted and ground-truth map points."""
    if preds is None:
        n_t = len(truths)
        return dict(
            parse_ok=False,
            tp=0,
            fp=0,
            fn=n_t,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            exact_match=False,
            mean_err=None,
            false_alarm=False,
            distractor_fp=0,
        )

    p_arr = np.asarray(preds, dtype=np.float64).reshape(-1, 2) if len(preds) else np.zeros((0, 2))
    t_arr = np.asarray(truths, dtype=np.float64).reshape(-1, 2) if len(truths) else np.zeros((0, 2))
    n_p, n_t = len(p_arr), len(t_arr)

    if n_p == 0 and n_t == 0:
        return dict(
            parse_ok=True,
            tp=0,
            fp=0,
            fn=0,
            precision=1.0,
            recall=1.0,
            f1=1.0,
            exact_match=True,
            mean_err=0.0,
            false_alarm=False,
            distractor_fp=0,
        )

    matched_errs: list[float] = []
    matched_p_idx: set[int] = set()
    if n_p > 0 and n_t > 0:
        dist = np.linalg.norm(p_arr[:, None, :] - t_arr[None, :, :], axis=-1)
        row_ind, col_ind = linear_sum_assignment(dist)
        for r, c in zip(row_ind, col_ind):
            if dist[r, c] <= tol:
                matched_errs.append(float(dist[r, c]))
                matched_p_idx.add(int(r))

    tp = len(matched_errs)
    fp = n_p - tp
    fn = n_t - tp
    prec = tp / n_p if n_p > 0 else (1.0 if n_t == 0 else 0.0)
    rec = tp / n_t if n_t > 0 else (1.0 if n_p == 0 else 0.0)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    distractor_fp = 0
    if distractors and fp > 0:
        d_arr = np.asarray(distractors, dtype=np.float64).reshape(-1, 2)
        for pi in range(n_p):
            if pi not in matched_p_idx:
                if float(np.linalg.norm(d_arr - p_arr[pi], axis=-1).min()) <= tol:
                    distractor_fp += 1

    return dict(
        parse_ok=True,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1=round(f1, 4),
        exact_match=(tp == n_t and fp == 0 and fn == 0),
        mean_err=round(float(np.mean(matched_errs)), 3) if matched_errs else None,
        false_alarm=(n_t == 0 and n_p > 0),
        distractor_fp=distractor_fp,
    )


def grade_item(item: dict, pred, tol_strict: float = 6.0, tol_relaxed: float = 10.0) -> dict:
    """Grade one parsed prediction against item ground truth."""
    qtype = item["qtype"]
    if qtype == "S1":
        ok = pred == item["answer"]
        return dict(correct=bool(ok), parse_ok=pred is not None)
    if qtype == "S2":
        strict = match_points(pred, item["answer"], tol=tol_strict, distractors=item.get("distractors"))
        relaxed = match_points(pred, item["answer"], tol=tol_relaxed, distractors=item.get("distractors"))
        return dict(
            correct=bool(strict["exact_match"]),
            parse_ok=strict["parse_ok"],
            strict=strict,
            relaxed=relaxed,
        )
    if qtype == "S3":
        ok = pred is not None and int(pred) == int(item["answer"])
        err = abs(int(pred) - int(item["answer"])) if pred is not None else None
        signed = (int(pred) - int(item["answer"])) if pred is not None else None
        return dict(correct=bool(ok), parse_ok=pred is not None, abs_err=err, signed_err=signed)
    raise ValueError(qtype)


def _mean_or_none(vals: list[float]) -> float | None:
    return round(float(np.mean(vals)), 4) if vals else None


def summarize_model(items_by_id: dict[str, dict], rows: list[dict], tol_strict: float = 6.0, tol_relaxed: float = 10.0) -> dict:
    """Compute full S1/S2/S3, twin-pair, consistency, and knob-breakdown metrics for one model."""
    by_q: dict[str, list[tuple[dict, dict, dict]]] = defaultdict(list)
    by_scene: dict[str, dict[str, dict]] = defaultdict(dict)

    for r in rows:
        it = items_by_id.get(r["id"])
        if it is None:
            continue
        g = grade_item(it, r.get("pred"), tol_strict=tol_strict, tol_relaxed=tol_relaxed)
        by_q[it["qtype"]].append((it, r, g))
        by_scene[it["scene_id"]][it["qtype"]] = dict(item=it, row=r, grade=g)

    # S1
    s1 = by_q["S1"]
    s1_acc = _mean_or_none([1.0 if g["correct"] else 0.0 for _, _, g in s1])
    s1_pos = [1.0 if g["correct"] else 0.0 for it, _, g in s1 if it["answer"] == "yes"]
    s1_neg = [1.0 if (r.get("pred") == "yes") else 0.0 for it, r, _ in s1 if it["answer"] == "no"]

    # S2
    s2 = by_q["S2"]
    s2_f1_s = _mean_or_none([g["strict"]["f1"] for _, _, g in s2])
    s2_rec_s = _mean_or_none([g["strict"]["recall"] for _, _, g in s2])
    s2_prec_s = _mean_or_none([g["strict"]["precision"] for _, _, g in s2])
    s2_exact_s = _mean_or_none([1.0 if g["strict"]["exact_match"] else 0.0 for _, _, g in s2])
    s2_f1_r = _mean_or_none([g["relaxed"]["f1"] for _, _, g in s2])
    s2_errs = [g["strict"]["mean_err"] for _, _, g in s2 if g["strict"]["mean_err"] is not None]
    s2_empty_fa = _mean_or_none([1.0 if g["strict"]["false_alarm"] else 0.0 for it, _, g in s2 if len(it["answer"]) == 0])
    total_fp = sum(g["strict"]["fp"] for _, _, g in s2)
    total_dfp = sum(g["strict"]["distractor_fp"] for _, _, g in s2)

    # S3
    s3 = by_q["S3"]
    s3_acc = _mean_or_none([1.0 if g["correct"] else 0.0 for _, _, g in s3])
    s3_mae = _mean_or_none([float(g["abs_err"]) for _, _, g in s3 if g["abs_err"] is not None])
    s3_bias = _mean_or_none([float(g["signed_err"]) for _, _, g in s3 if g["signed_err"] is not None])

    # Empty-vs-occupied counterfactual twin pairs (evaluated on S2 strict exact match, and S1)
    twin_pairs: dict[str, dict[str, dict]] = defaultdict(dict)
    for it, r, g in s2:
        if it.get("twin_group"):
            twin_pairs[it["twin_group"]][it["twin_role"]] = g
    s2_twin_both = _mean_or_none([
        1.0 if (p["empty"]["strict"]["exact_match"] and p["occupied"]["strict"]["exact_match"]) else 0.0
        for p in twin_pairs.values()
        if "empty" in p and "occupied" in p
    ])

    # Cross-task consistency per scene (S1 vs S2 count vs S3 count)
    cons_checks: list[float] = []
    for sid, qs in by_scene.items():
        if {"S1", "S2", "S3"}.issubset(qs):
            p1 = qs["S1"]["row"].get("pred")
            p2 = qs["S2"]["row"].get("pred")
            p3 = qs["S3"]["row"].get("pred")
            if p1 is not None and p2 is not None and p3 is not None:
                c1 = p1 == "yes"
                c2 = len(p2) > 0
                c3 = int(p3) > 0
                ok = (c1 == c2 == c3) and (len(p2) == int(p3))
                cons_checks.append(1.0 if ok else 0.0)

    # Knob breakdowns on S2 strict F1
    breakdowns: dict[str, dict[str, float | None]] = {}
    for knob in ("altitude_tier", "clutter_tier", "occlusion", "lighting", "fire_stage"):
        grp: dict[str, list[float]] = defaultdict(list)
        for it, _, g in s2:
            val = str(it["knobs"].get(knob, "none"))
            if knob == "fire_stage" and val == "none":
                continue
            grp[val].append(g["strict"]["f1"])
        breakdowns[knob] = {k: _mean_or_none(v) for k, v in sorted(grp.items())}

    return dict(
        n_items=len(rows),
        s1_acc=s1_acc,
        s1_tpr=_mean_or_none(s1_pos),
        s1_empty_fpr=_mean_or_none(s1_neg),
        s2_f1_strict=s2_f1_s,
        s2_recall_strict=s2_rec_s,
        s2_prec_strict=s2_prec_s,
        s2_exact_strict=s2_exact_s,
        s2_f1_relaxed=s2_f1_r,
        s2_mean_err=_mean_or_none(s2_errs),
        s2_empty_fa=s2_empty_fa,
        s2_distractor_fp_share=round(total_dfp / total_fp, 4) if total_fp > 0 else 0.0,
        s3_acc=s3_acc,
        s3_mae=s3_mae,
        s3_bias=s3_bias,
        s2_twin_both_ok=s2_twin_both,
        cross_task_consistency=_mean_or_none(cons_checks),
        breakdowns=breakdowns,
    )


def _blob_detect_points(image_path: Path, border_px: int = 40, max_peaks: int = 3) -> list[list[float]]:
    """Classical CV anomaly/blob baseline using local Difference-of-Gaussians saliency peaks."""
    arr = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    inner = arr[border_px : h - border_px, border_px : w - border_px]
    # Local multi-scale DoG anomaly energy across RGB channels
    g_small = ndimage.gaussian_filter(inner, sigma=(2.0, 2.0, 0))
    g_large = ndimage.gaussian_filter(inner, sigma=(9.0, 9.0, 0))
    sal = np.linalg.norm(g_small - g_large, axis=-1)
    # Suppress gridlines (every 10 units)
    span = inner.shape[0]
    for u in range(10, 100, 10):
        pos = int(round((u / 100.0) * span))
        sal[:, max(0, pos - 3) : min(span, pos + 4)] = 0.0
        sal[max(0, pos - 3) : min(span, pos + 4), :] = 0.0

    # Local maxima above a robust threshold
    max_filt = ndimage.maximum_filter(sal, size=29)
    med, mad = float(np.median(sal)), float(np.median(np.abs(sal - np.median(sal)))) + 1e-5
    thresh = med + 6.0 * mad
    ys, xs = np.where((sal == max_filt) & (sal > thresh))
    scores = sal[ys, xs]
    order = np.argsort(-scores)[:max_peaks]
    pts = []
    for idx in order:
        mx, my = px_to_map(float(xs[idx]) + border_px, float(ys[idx]) + border_px, image_size=w, border_px=border_px)
        if 3.0 <= mx <= 97.0 and 3.0 <= my <= 97.0:
            pts.append([round(mx, 1), round(my, 1)])
    return pts


def run_sar_baselines(items_path: Path, out_dir: Path, data_dir: Path | None = None, seed: int = 0) -> list[Path]:
    """Generate random, majority, and classical DoG blob-detector baselines for SAR items."""
    items = [json.loads(l) for l in open(items_path)]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(data_dir) if data_dir is not None else Path(items_path).parent
    rng = np.random.default_rng(seed)

    s1_maj = Counter(it["answer"] for it in items if it["qtype"] == "S1").most_common(1)[0][0]
    s3_maj = Counter(it["answer"] for it in items if it["qtype"] == "S3").most_common(1)[0][0]

    blob_cache: dict[str, list[list[float]]] = {}
    for it in items:
        img_key = it["image"]
        if img_key not in blob_cache:
            p = root / img_key
            blob_cache[img_key] = _blob_detect_points(p) if p.exists() else []

    writers = {
        "random": [],
        "majority": [],
        "blob": [],
    }
    for it in items:
        q = it["qtype"]
        # random
        if q == "S1":
            rp = "yes" if rng.random() < 0.5 else "no"
        elif q == "S2":
            k = int(rng.integers(0, 4))
            rp = [[round(float(rng.uniform(8, 92)), 1), round(float(rng.uniform(8, 92)), 1)] for _ in range(k)]
        else:
            rp = int(rng.integers(0, 4))

        # majority
        if q == "S1":
            mp = s1_maj
        elif q == "S2":
            mp = []
        else:
            mp = s3_maj

        # classical blob detector
        pts = blob_cache[it["image"]]
        if q == "S1":
            bp = "yes" if len(pts) > 0 else "no"
        elif q == "S2":
            bp = pts
        else:
            bp = len(pts)

        for name, pred in (("random", rp), ("majority", mp), ("blob", bp)):
            g = grade_item(it, pred)
            writers[name].append(
                dict(
                    id=it["id"],
                    model=f"baseline:{name}",
                    raw="",
                    pred=pred,
                    correct=g["correct"],
                    answer=it["answer"],
                    grade=g,
                )
            )

    paths = []
    for name, rows in writers.items():
        p = out_dir / f"baseline-{name}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser(description="Run SAR baselines and print summary metrics.")
    ap.add_argument("--items", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run_sar_baselines(
        Path(args.items),
        Path(args.out_dir),
        data_dir=Path(args.data_dir) if args.data_dir else None,
        seed=args.seed,
    )
    items_by_id = {it["id"]: it for it in (json.loads(l) for l in open(args.items))}
    for f in sorted(glob.glob(str(Path(args.out_dir) / "*.jsonl"))):
        rows = [json.loads(l) for l in open(f)]
        if not rows:
            continue
        s = summarize_model(items_by_id, rows)
        name = Path(f).stem
        print(
            f"{name:28s} | S1={s['s1_acc'] or 0:.3f} (FPR={s['s1_empty_fpr'] or 0:.3f}) "
            f"| S2_F1@6={s['s2_f1_strict'] or 0:.3f} F1@10={s['s2_f1_relaxed'] or 0:.3f} "
            f"| S3_acc={s['s3_acc'] or 0:.3f} MAE={s['s3_mae'] or 0:.2f}"
        )


if __name__ == "__main__":
    main()
