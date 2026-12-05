"""Dataset-level checks: label legibility and balanced selection of the main T1 items."""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def check_legibility(boxes, w: int, h: int, gap: float = 4.0, slack: float = 2.0) -> bool:
    """All label boxes inside the image and no two closer than `gap` pixels."""
    for x0, y0, x1, y1 in boxes:
        if x0 < -slack or y0 < -slack or x1 > w + slack or y1 > h + slack:
            return False
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if a[0] - gap < b[2] and b[0] - gap < a[2] and a[1] - gap < b[3] and b[1] - gap < a[3]:
                return False
    return True


def theta_bin_name(theta: float, bins) -> str:
    for lo, hi in bins:
        if lo <= theta <= hi:
            return f"{lo}-{hi}"
    raise ValueError(f"theta {theta} outside bins")


def _dist_half(items: list[dict]) -> dict[str, str]:
    """'near' / 'far' for each item, split at the median distance of these items."""
    if not items:
        return {}
    med = float(np.median([it["knobs"]["dist"] for it in items]))
    return {it["id"]: "near" if it["knobs"]["dist"] < med else "far" for it in items}


def _equalize(groups, rng) -> tuple[list[dict], dict]:
    """groups: {cell: {class: [items]}} with every class present; keep min class count per cell."""
    selected, report = [], {}
    for cell in sorted(groups):
        sub = groups[cell]
        k = min(len(v) for v in sub.values())
        report[cell] = k
        for lst in sub.values():
            idx = rng.permutation(len(lst))[:k]
            selected.extend(lst[i] for i in sorted(idx))
    return selected, report


def select_balanced(items: list[dict], bins, rng: np.random.Generator, min_per_cell: int = 0,
                    strict: bool = False, by_tier: bool = True, dist_split: bool = False) -> tuple[list[dict], dict]:
    """Within each (theta bin[, margin tier][, near/far]) cell, and separately among targets the camera sees and
    targets it does not, keep equal numbers of yes and no. The camera's view is then independent of the true answer
    (copying the camera scores exactly 50 %), and with dist_split so is the target's distance.
    Returns (selected, {cell: number of yes/no pairs})."""
    cells = defaultdict(list)
    for it in items:
        k = it["knobs"]
        cells[theta_bin_name(k["theta"], bins) + (f"/{k['margin_tier']}" if by_tier else "")].append(it)
    selected, report = [], {}
    for cell, lst in sorted(cells.items()):
        half = _dist_half(lst) if dist_split else {}
        groups = {}
        for it in lst:
            key = (half.get(it["id"], ""), it["knobs"]["cam_vis"])
            groups.setdefault(key, {"yes": [], "no": []})[it["answer"]].append(it)
        sel, rep = _equalize(groups, rng)
        selected += sel
        report[cell] = sum(rep.values())
    short = [f"{c} ({k} < {min_per_cell})" for c, k in report.items() if k < min_per_cell]
    if short and strict:
        raise ValueError("balanced cells short: " + ", ".join(short))
    return selected, report


def balance_yes_no(items: list[dict], rng: np.random.Generator, by_dist: bool = False) -> list[dict]:
    """Equal numbers of yes and no answers (within the near and far halves when by_dist)."""
    half = _dist_half(items) if by_dist else {}
    groups = {}
    for it in items:
        g = groups.setdefault(half.get(it["id"], "all"), {"yes": [], "no": []})
        g[it["answer"]].append(it)
    return _equalize(groups, rng)[0]


def cap_classes(items: list[dict], rng: np.random.Generator) -> list[dict]:
    """Cap every answer class at the median class size, so no answer dominates (T2, T4)."""
    by = defaultdict(list)
    for it in items:
        by[it["answer"]].append(it)
    if not by:
        return []
    cap = int(np.median([len(v) for v in by.values()]))
    out = []
    for lst in by.values():
        idx = rng.permutation(len(lst))[:cap]
        out.extend(lst[i] for i in sorted(idx))
    return out
