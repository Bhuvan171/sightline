"""Results site (one page, black, Apple-style): a live grading demo, why it matters, the leaderboard (every model on
the same questions) with a panel per model, findings that open into charts, a question explorer with every model's
answer, and how answers are checked. Explanations stay hidden until clicked.

python -m sightline.report --data data/v2 --results results/v2 --out site      (or: make report)
Chart colors: dataviz reference palette, dark steps, validated on the card surface. Styles and script:
sightline/report_assets/.
"""
from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sightline.metrics import bootstrap_ci, load_results, summarize_model

ASSETS = Path(__file__).parent / "report_assets"
RULES = {"camera": "Rule: copy what the camera sees", "highest": "Rule: yes if the drone is high",
         "nearest": "Rule: yes if the target is near", "majority": "Rule: always the most common answer",
         "random": "Rule: random guess"}
QUANT = re.compile(r"-(AWQ-4bit|awq-sym|INT4|FP8)$", re.I)
BINS = ["0-45", "45-90", "90-135", "135-180"]


def esc(s) -> str:
    return html.escape(str(s))


def pct(x, d=1) -> str:
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{d}f}%"


def tip(text) -> str:
    return f' data-tip="{esc(text)}"'


def table(headers, rows) -> str:
    h = "".join(f"<th>{esc(c)}</th>" for c in headers)
    b = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<details><summary>Show table</summary><table class="plain"><tr>{h}</tr>{b}</table></details>'


def legend(series) -> str:
    return '<div class="legend">' + "".join(
        f'<span><span class="sw" style="background:var({c})"></span>{esc(n)}</span>' for n, c in series) + "</div>"


def line_chart(xcats, series, w=860, h=320, ylo=0.3, yhi=1.0, refs=()) -> str:
    """series: [(name, css_var, [(acc, lo, hi) | None per x])]; refs: [(y, label)] thin reference lines."""
    ml, mr, mt, mb = 52, 220, 16, 40
    pw, ph = w - ml - mr, h - mt - mb
    xs = [ml + pw * (i + 0.5) / len(xcats) for i in range(len(xcats))]

    def y(v):
        return mt + ph * (1 - (v - ylo) / (yhi - ylo))

    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img">']
    for t in np.arange(ylo, yhi + 1e-9, 0.1):
        out.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="var(--grid)"/>'
                   f'<text x="{ml - 8}" y="{y(t) + 4:.1f}" text-anchor="end">{100 * t:.0f}%</text>')
    for v, lab in refs:
        out.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="var(--axis)"/>'
                   f'<text x="{ml + 6}" y="{y(v) - 6:.1f}">{esc(lab)}</text>')
    for x, c in zip(xs, xcats):
        out.append(f'<text x="{x:.1f}" y="{h - 14}" text-anchor="middle">{esc(c)}</text>')
    ends = []
    for name, color, pts in series:
        good = [(x, p, c) for x, p, c in zip(xs, pts, xcats) if p is not None]
        if not good:
            continue
        band = [f"{x:.1f},{y(p[2]):.1f}" for x, p, _ in good] + [f"{x:.1f},{y(p[1]):.1f}" for x, p, _ in reversed(good)]
        out.append(f'<polygon points="{" ".join(band)}" fill="var({color})" opacity="0.10"/>')
        out.append(f'<polyline points="{" ".join(f"{x:.1f},{y(p[0]):.1f}" for x, p, _ in good)}" fill="none" '
                   f'stroke="var({color})" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        for x, p, c in good:
            out.append(f'<circle cx="{x:.1f}" cy="{y(p[0]):.1f}" r="5" fill="var({color})" stroke="var(--surface-1)" '
                       f'stroke-width="2"/><circle cx="{x:.1f}" cy="{y(p[0]):.1f}" r="12" fill="transparent"'
                       f'{tip(f"{name} · {c}: {pct(p[0])} (95% CI {pct(p[1])}–{pct(p[2])})")}/>')
        x, p, _ = good[-1]
        ends.append([y(p[0]) + 4, x + 10, f"{name} {pct(p[0], 0)}"])
    ends.sort()
    for i in range(1, len(ends)):                       # keep end labels from overlapping
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 15)
    for ly, lx, text in ends:
        out.append(f'<text class="lbl" x="{lx:.1f}" y="{ly:.1f}">{esc(text)}</text>')
    out.append("</svg>")
    return "".join(out)


def dots(rows, series, w=860, row_h=28, xlo=0.0, xhi=1.0, refs=()) -> str:
    """rows: [(label, [value | None per series])]; one dot per series on a shared axis, joined by a thin line."""
    ml, mr, mt = 290, 30, 22
    pw = w - ml - mr
    h = mt + row_h * len(rows) + 30

    def x(v):
        return ml + pw * (min(max(v, xlo), xhi) - xlo) / (xhi - xlo)

    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img">']
    for t in np.arange(xlo, xhi + 1e-9, 0.1):
        out.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{mt}" y2="{h - 26}" stroke="var(--grid)"/>'
                   f'<text x="{x(t):.1f}" y="{h - 10}" text-anchor="middle">{100 * t:.0f}%</text>')
    for v, lab in refs:
        out.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{mt - 6}" y2="{h - 26}" stroke="var(--axis)"/>'
                   f'<text x="{x(v) + 4:.1f}" y="{mt - 8}">{esc(lab)}</text>')
    for i, (lab, vals) in enumerate(rows):
        yc = mt + row_h * i + row_h / 2
        out.append(f'<text class="lbl" x="{ml - 10}" y="{yc + 4:.1f}" text-anchor="end">{esc(lab)}</text>')
        have = [v for v in vals if v is not None and v == v]
        if len(have) >= 2:
            out.append(f'<line x1="{x(min(have)):.1f}" x2="{x(max(have)):.1f}" y1="{yc:.1f}" y2="{yc:.1f}" '
                       f'stroke="var(--grid)" stroke-width="3"/>')
        for v, (n, c) in zip(vals, series):
            if v is None or v != v:
                continue
            out.append(f'<circle cx="{x(v):.1f}" cy="{yc:.1f}" r="6" fill="var({c})" stroke="var(--surface-1)" '
                       f'stroke-width="2"/><circle cx="{x(v):.1f}" cy="{yc:.1f}" r="12" fill="transparent"'
                       f'{tip(f"{lab} · {n}: {pct(v)}")}/>')
    out.append("</svg>")
    return "".join(out)


def coef_chart(rows, w=860, row_h=30) -> str:
    """rows: [(label, coef, se)] -> dot with 95% whisker on a symmetric axis around 0 (log-odds of a correct answer)."""
    ml, mr, mt = 300, 40, 10
    pw = w - ml - mr
    h = mt + row_h * len(rows) + 30
    lim = max([abs(c) + 2 * se for _, c, se in rows] + [0.5])
    step = next(st for st in (0.5, 1, 2, 5, 10) if lim / st <= 4)
    lim = float(np.ceil(lim / step) * step)

    def x(v):
        return ml + pw * (v + lim) / (2 * lim)

    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img">']
    for t in np.arange(-lim, lim + 1e-9, step):
        out.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{mt}" y2="{h - 26}" stroke="var(--grid)"/>'
                   f'<text x="{x(t):.1f}" y="{h - 10}" text-anchor="middle">{t:+.1f}</text>')
    out.append(f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{mt}" y2="{h - 26}" stroke="var(--axis)"/>')
    for i, (lab, c, se) in enumerate(rows):
        yc = mt + row_h * i + row_h / 2
        out.append(f'<text class="lbl" x="{ml - 10}" y="{yc + 4:.1f}" text-anchor="end">{esc(lab)}</text>'
                   f'<line x1="{x(c - 1.96 * se):.1f}" x2="{x(c + 1.96 * se):.1f}" y1="{yc:.1f}" y2="{yc:.1f}" '
                   f'stroke="var(--text-primary)" stroke-width="1.5"/>'
                   f'<circle cx="{x(c):.1f}" cy="{yc:.1f}" r="6" fill="var(--s1)" stroke="var(--surface-1)" '
                   f'stroke-width="2"/><circle cx="{x(c):.1f}" cy="{yc:.1f}" r="12" fill="transparent"'
                   f'{tip(f"{lab}: {c:+.2f} (95% CI {c - 1.96 * se:+.2f} to {c + 1.96 * se:+.2f})")}/>')
    out.append("</svg>")
    return "".join(out)


def profile_svg(rows_s, rows_h, drone_z, tgt_z, dist, block_s, w=520, h=190) -> str:
    """Height profile along drone -> target: the surface the solvers use, the sight line and the deciding point."""
    ml, mr, mt, mb = 46, 12, 10, 26
    pw, ph = w - ml - mr, h - mt - mb
    zlo = min(min(rows_h), tgt_z) - 5
    zhi = max(max(rows_h), drone_z) + 5

    def X(s):
        return ml + pw * s

    def Y(z):
        return mt + ph * (1 - (z - zlo) / (zhi - zlo))

    pts = " ".join(f"{X(s):.1f},{Y(z):.1f}" for s, z in zip(rows_s, rows_h))
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="height profile from drone to target">',
           f'<polygon points="{X(0):.1f},{Y(zlo):.1f} {pts} {X(1):.1f},{Y(zlo):.1f}" fill="var(--terrain)"/>',
           f'<line x1="{X(0):.1f}" y1="{Y(drone_z):.1f}" x2="{X(1):.1f}" y2="{Y(tgt_z):.1f}" stroke="var(--s1)" '
           f'stroke-width="2"/>',
           f'<circle cx="{X(0):.1f}" cy="{Y(drone_z):.1f}" r="5" fill="var(--s1)"{tip(f"drone, {drone_z:.0f} m")}/>'
           f'<text class="lbl" x="{X(0) + 8:.1f}" y="{Y(drone_z) - 6:.1f}">drone</text>',
           f'<circle cx="{X(1):.1f}" cy="{Y(tgt_z):.1f}" r="5" fill="var(--s1)"{tip(f"person, eyes at {tgt_z:.0f} m")}/>'
           f'<text class="lbl" x="{X(1) - 8:.1f}" y="{Y(tgt_z) - 8:.1f}" text-anchor="end">person</text>',
           f'<text x="{ml - 6}" y="{Y(zhi) + 10:.1f}" text-anchor="end">{zhi:.0f} m</text>',
           f'<text x="{ml - 6}" y="{Y(zlo):.1f}" text-anchor="end">{zlo:.0f} m</text>',
           f'<text x="{X(0.5):.1f}" y="{h - 6}" text-anchor="middle">{dist:.0f} m from drone to person</text>']
    if block_s is not None:
        out.append(f'<line x1="{X(block_s):.1f}" x2="{X(block_s):.1f}" y1="{mt}" y2="{Y(zlo):.1f}" '
                   f'stroke="var(--s2)" stroke-width="2"{tip("deciding point")}/>')
    out.append("</svg>")
    return "".join(out)


def balanced_ci(g: pd.DataFrame, n: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of the accuracy on yes items and on no items, with a 95% bootstrap CI that resamples scenes."""
    k = g.groupby(["scene_id", g.answer == "yes"]).correct.agg(["sum", "count"]).unstack(fill_value=0)
    s, c = k["sum"].to_numpy(float), k["count"].to_numpy(float)          # columns: [no, yes]
    est = lambda S, C: float(np.mean(S.sum(0) / np.maximum(C.sum(0), 1)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(k), (n, len(k)))
    boots = [est(s[i], c[i]) for i in idx]
    return est(s, c), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def clean_raw(raw, n=700) -> str:
    """The part of a model's reply a reader wants: after any thinking block, without chat-template tokens."""
    s = str(raw or "")
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1]
    s = re.sub(r"<\|[^|>]*\|>", " ", s).strip()
    if not s:
        return "(no answer after its reasoning; it ran out of tokens)" if raw else ""
    return s if len(s) <= n else s[:n].rstrip() + " …"


def yes_rate(g, mask) -> float | None:
    sub = g[mask]
    return float((sub.pred == "yes").mean()) if len(sub) else None


def acc_of(g) -> float | None:
    return float(g.correct.mean()) if len(g) else None


# ---------------------------------------------------------------- question explorer: picking and rendering

def pick_questions(t1s: pd.DataFrame, models: list[str], n_per_cell: int, seed: int = 0) -> list[str]:
    """Items answered by the most models, spread over (answer x camera agrees) and over difficulty."""
    g = t1s[t1s.model.isin(models)]
    by = g.groupby("id").agg(n=("correct", "size"), frac=("correct", "mean"), answer=("answer", "first"),
                             cam=("cam_vis", "first"))
    by = by[by.n >= by.n.max()]
    out = []
    for (ans, cam), cell in by.groupby(["answer", "cam"]):
        cell = cell.sort_values("frac")
        idx = np.unique(np.linspace(0, len(cell) - 1, min(n_per_cell, len(cell))).round().astype(int))
        out += list(cell.index[idx])
    return out


def render_questions(data: Path, site: Path, rows: list[dict], scenes: dict) -> dict:
    """Camera image (as JPEG), the drone's own view, the height profile and the deciding-point facts per item."""
    from PIL import Image

    from sightline.los import surface_profile
    from sightline.render import Cam, Renderer, draw_overlay
    from sightline.terrain import load_patch

    out_dir = site / "img" / "q"
    out_dir.mkdir(parents=True, exist_ok=True)
    done = {}
    rows = sorted(rows, key=lambda it: scenes[it["scene_id"]]["patch"])     # one renderer alive at a time
    current, p, r = None, None, None
    for it in rows:
        s = scenes[it["scene_id"]]
        if s["patch"] != current:
            if r is not None:
                r.r.delete()
            p = load_patch(Path("data/patches") / s["region"] / f"{s['patch']}.npz")
            r, current = Renderer(p), s["patch"]
        t = next(t for t in s["targets"] if t["label"] == it["target"])
        d = np.array(s["drone"]["ground"]) + [0, 0, it["agl"]]
        cam_jpg, drone_jpg = out_dir / f"{it['id']}.jpg", out_dir / f"{it['id']}_drone.jpg"
        if not cam_jpg.exists():
            Image.open(data / it["split"] / "images" / it["image"]).convert("RGB").save(cam_jpg, quality=84)
        if not drone_jpg.exists():
            cam = Cam(pos=d, look_at=np.array(t["eye"]), hfov_deg=45, width=640, height=480)
            rgb, depth = r.render(cam, haze=True)
            im, _ = draw_overlay(rgb, depth, cam, [dict(label=t["label"], kind="target",
                                                        ground_xyz=np.array(t["ground"]))])
            im.save(drone_jpg, quality=84)
        sp, hp = surface_profile(p.dsm, p.cell, d[:2], t["eye"][:2])
        dist = float(np.hypot(*(np.array(t["eye"][:2]) - d[:2])))
        bf = t.get("block_frac")
        bs = 1 - bf if bf is not None and bf == bf else None
        done[it["id"]] = dict(profile=profile_svg(list(sp), list(hp), float(d[2]), float(t["eye"][2]), dist, bs),
                              dist=dist, decide=None if bs is None else bs * dist, block_type=t.get("block_type"))
    if r is not None:
        r.r.delete()
    return done


# ---------------------------------------------------------------- page

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v2")
    ap.add_argument("--results", default="results/v2")
    ap.add_argument("--out", default="site")
    ap.add_argument("--no-gallery", action="store_true", help="skip the question explorer (no rendering)")
    args = ap.parse_args()
    data, res, site = Path(args.data), Path(args.results), Path(args.out)
    site.mkdir(parents=True, exist_ok=True)
    meta = {m["name"]: m for m in yaml.safe_load(open("configs/models.yaml"))}

    def info(m):
        return meta.get(m) or meta.get(m.split("-ft")[0], {})

    def name(m):
        if m.startswith("baseline:"):
            return RULES.get(m.split(":", 1)[1], m)
        if m.startswith("human:"):
            return "Human (" + m.split(":", 1)[1] + ")"
        base = meta.get(m.split("-ft")[0], {})
        n = QUANT.sub("", base.get("hf", m).split("/")[-1]).replace("_", ".")
        n = n[0].upper() + n[1:]
        if "-ft" in m:
            n = n.replace("-Instruct", "")
        if m.endswith("-ft-mix"):
            return n + " + our fine-tune (NL + Himalaya)"
        if m.endswith("-ft"):
            return n + " + our fine-tune (NL)"
        return n

    # ---- load both test sets; humans only count with a real number of answers
    dfs = {}
    for split in ("nl_test", "him_test"):
        files = sorted((res / split).glob("*.jsonl"))
        if files and (data / split / "core.jsonl").exists():
            d = load_results(data / split / "core.jsonl", files)
            d = d[~d.blind]
            n = d.groupby("model").size()
            dfs[split] = d[~d.model.isin([m for m in n.index if m.startswith("human:") and n[m] < 100])]
    if "nl_test" not in dfs:
        raise SystemExit("no results yet")
    nl, him = dfs["nl_test"], dfs.get("him_test", pd.DataFrame(columns=dfs["nl_test"].columns))
    shared = {s: {json.loads(l)["id"] for l in open(data / s / "core_small.jsonl")}
              for s in ("nl_test", "him_test") if (data / s / "core_small.jsonl").exists()}

    def t1(d, variant="oblique"):
        return d[d.main & (d.qtype == "T1") & (d.variant == variant)]

    t1_all = t1(nl)
    t1s = t1_all[t1_all.id.isin(shared["nl_test"])]               # the questions every model answered
    txs = t1(nl, "text")[lambda d: d.id.isin(shared["nl_test"])]
    h1s = t1(him)[lambda d: d.id.isin(shared.get("him_test", set()))]
    n_shared, n_shared_h = t1s.id.nunique(), h1s.id.nunique()
    models = [m for m in nl.model.unique() if not m.startswith("baseline:")]
    rules = [m for m in nl.model.unique() if m.startswith("baseline:") and m.split(":")[1] in RULES]

    # ---- per-model numbers, all on the shared questions
    st = {}
    # where the altitude rule ("a higher drone sees more") is right / wrong, per question id
    alt_ok = t1s[t1s.model == "baseline:highest"].set_index("id").correct.astype(bool)
    alt_ok_all = t1_all[t1_all.model == "baseline:highest"].set_index("id").correct.astype(bool)
    for m in models + rules:
        g, gt, gh, ga = t1s[t1s.model == m], txs[txs.model == m], h1s[h1s.model == m], t1_all[t1_all.model == m]
        if not len(g):
            continue
        cam = g.cam_vis.astype(bool)
        full = ga if len(ga) > 1.5 * len(g) else None
        main_full = nl[(nl.model == m) & nl.main] if full is not None else None
        qacc = lambda q, v: acc_of(main_full[(main_full.qtype == q) & (main_full.variant == v)]) if full is not None else None
        st[m] = dict(acc=bootstrap_ci(g), n=len(g), yes_can=yes_rate(g, g.answer == "yes"),
                     yes_blk=yes_rate(g, g.answer == "no"), cam_yes=yes_rate(g, cam), cam_no=yes_rate(g, ~cam),
                     theta=[(b, acc_of(g[g.theta_bin == b]), int((g.theta_bin == b).sum())) for b in BINS],
                     text=acc_of(gt), n_text=len(gt), him=bootstrap_ci(gh) if len(gh) else None, n_him=len(gh),
                     full=bootstrap_ci(full) if full is not None else None, n_full=0 if full is None else len(full),
                     map=qacc("T1", "topdown"), t2=qacc("T2", "oblique"), t4=qacc("T4", "oblique"),
                     unparsed=float(g.pred.isna().mean()),
                     rr=acc_of(g[g.id.map(alt_ok) == True]), rw=acc_of(g[g.id.map(alt_ok) == False]),  # noqa: E712
                     rw_full=bootstrap_ci(ga[ga.id.map(alt_ok_all) == False]) if full is not None else None)  # noqa: E712
    models = [m for m in models if m in st]
    order = sorted(models, key=lambda m: -st[m]["acc"][0])
    best_rule = max(rules, key=lambda m: st[m]["acc"][0]) if rules else None
    rule_acc = st[best_rule]["acc"][0] if best_rule else 0.5

    # ---- question explorer: pick, render, and collect every model's answer
    qs, qinfo = [], {}
    if not args.no_gallery:
        scenes = {}
        for split in ("nl_test", "him_test"):
            for l in open(data / split / "scenes.jsonl"):
                s = json.loads(l)
                scenes[s["scene_id"]] = s
        done_nl = [m for m in models if st[m]["n"] >= n_shared]           # models that finished each shared set
        done_h = [m for m in models if st[m]["n_him"] >= n_shared_h]
        ids = pick_questions(t1s, done_nl, 6) + (pick_questions(h1s, done_h, 3) if len(h1s) else [])
        allq = pd.concat([t1s, h1s])
        rows = [allq[allq.id == i].iloc[0].to_dict() for i in ids]
        qinfo = render_questions(data, site, rows, scenes)
        for it in rows:
            ans = allq[(allq.id == it["id"]) & allq.model.isin(models)].set_index("model")
            qs.append(dict(it=it, ans=ans, frac=float(ans.correct.mean()), k=int(ans.correct.sum()), n=len(ans)))

    def short(m):
        n = name(m)
        for a, b in (("-Instruct-2506", ""), ("-Instruct", ""), ("-RL-2508", "-RL"), ("NVIDIA-", ""), ("-it", ""),
                     (" + our fine-tune (NL + Himalaya)", " + ours (mix)"), (" + our fine-tune (NL)", " + ours")):
            n = n.replace(a, b)
        return n

    def short_q(it):
        return f"Can the drone see {it['target']}?"

    def said(r):
        return "?" if r is None or r.pred is None or r.pred != r.pred else str(r.pred)

    def why_text(it, qi):
        bt = {"terrain": "hill", "building": "building"}.get(qi["block_type"], "ground")
        if it["answer"] == "yes":
            return f"The sight line clears the nearest {bt} by {abs(it['gap_m']):.0f} m."
        return f"A {bt} blocks the sight line, {qi['decide']:.0f} m from the drone."

    # ---- leaderboard: bars from zero, 95% interval whisker, chance and no-picture-rule lines
    def bar(label, v, color, half=True, n=None) -> str:
        if v is None:
            return (f'<div class="hb"><span class="l">{esc(label)}</span><span class="t"></span>'
                    f'<span class="v muted">–</span></div>')
        t = f"{label}: {pct(v)}" + (f" ({n} questions)" if n else "")
        return (f'<div class="hb"{tip(t)}><span class="l">{esc(label)}</span><span class="t">'
                f'{"<i class=half></i>" if half else ""}<span class="f" style="width:{100 * v:.1f}%;'
                f'background:var({color})"></span></span><span class="v">{pct(v, 0)}</span></div>')

    def mini(title, note, bars) -> str:
        return f'<div class="mini"><h4>{esc(title)}<i class="info"{tip(note)}>i</i></h4>{"".join(bars)}</div>'

    def panel(m) -> str:
        s, i = st[m], info(m)
        bits = [i.get("family", ""), i.get("precision", ""), "thinking" if i.get("think") else "",
                f"{s['n']}/{n_shared} questions scored"]
        minis = [
            mini("Says “yes”", "A model that reads the terrain is high on the first bar and low on the second.",
                 [bar("when it can see", s["yes_can"], "--s1", False), bar("when blocked", s["yes_blk"], "--s2", False)]),
            mini("Copies the camera?", "How often it says yes. The truth is about half yes in both rows, so a gap "
                 "means it reports the camera's view, not the drone's.",
                 [bar("camera sees it", s["cam_yes"], "--s1", False), bar("camera doesn't", s["cam_no"], "--s2", False)]),
            mini("By camera–drone angle", "Accuracy. Dashed line = chance. A bigger angle means the camera's view "
                 "differs more from the drone's.", [bar(f"{b}°", a, "--s1", True, n) for b, a, n in s["theta"]]),
            mini("Other forms", "Accuracy on the same yes/no question as a photo, as an exact height table (no "
                 "picture), and in the unseen Himalaya.",
                 [bar("photo", s["acc"][0], "--s1", True, s["n"]), bar("height table", s["text"], "--s1", True, s["n_text"]),
                  bar("Himalaya", s["him"][0] if s["him"] else None, "--s1", True, s["n_him"])]),
        ]
        return (f'<div class="lb-panel" hidden><p class="muted small" style="margin:2px 0 10px">'
                f'{esc(" · ".join(b for b in bits if b))}</p><div class="minis">{"".join(minis)}</div></div>')

    def chips(m) -> str:
        i = info(m)
        c = '<span class="chip ours">ours</span>' if "-ft" in m else ""
        if i.get("think"):
            c += '<span class="chip">thinking</span>'
        if st[m]["n"] < n_shared:
            c += f'<span class="chip"{tip("Still being scored")}>{st[m]["n"]}/{n_shared}</span>'
        return c

    rows_lb = []
    for k, m in enumerate(order, 1):
        a, lo, hi = st[m]["acc"]
        rows_lb.append(
            f'<button class="lb-row" type="button" aria-expanded="false"><span class="rk">{k}</span>'
            f'<span class="nm">{esc(short(m))}{chips(m)}</span><span class="track">'
            f'<i class="ref" style="left:50%"></i><i class="ref rule" style="left:{100 * rule_acc:.1f}%"></i>'
            f'<i class="fill" style="width:{100 * a:.1f}%"></i><i class="ci" style="left:{100 * lo:.1f}%;'
            f'width:{100 * (hi - lo):.1f}%"{tip(f"{name(m)}: {pct(a)} (95% interval {pct(lo, 0)}–{pct(hi, 0)})")}></i>'
            f'</span><span class="val">{pct(a, 0)}</span></button>{panel(m)}')
    leaderboard = (f'<div class="lb">{"".join(rows_lb)}<div class="lb-foot"><span><i></i>chance 50%</span>'
                   f'<span><i class="rule"></i>no-picture rule {pct(rule_acc, 0)}</span>'
                   f'<span>tap a model for details</span></div></div>')

    # ---- the grading demo: a handful of questions, every model's answer, the truth
    def demo_pick() -> list[dict]:
        nlq = [q for q in qs if q["it"]["split"] == "nl_test"]
        hq = [q for q in qs if q["it"]["split"] == "him_test"]
        cam = lambda q: bool(q["it"]["cam_vis"])
        want = [(nlq, lambda q: cam(q) and q["it"]["answer"] == "no" and 0.1 <= q["frac"] <= 0.5),
                (nlq, lambda q: not cam(q) and q["it"]["answer"] == "yes" and 0.3 <= q["frac"] <= 0.8),
                (hq, lambda q: q["it"]["answer"] == "no" and q["frac"] <= 0.5),
                (nlq, lambda q: q["it"]["answer"] == "yes" and q["frac"] >= 0.8),
                (hq, lambda q: q["it"]["answer"] == "yes")]
        out = []
        for pool, ok in want:
            c = [q for q in pool if ok(q) and q not in out]
            if c:
                out.append(c[len(c) // 2])
        return out

    demo_q = demo_pick()
    demo_json, demo_tpl = [], []
    for q in demo_q:
        it, qi, ans = q["it"], qinfo[q["it"]["id"]], q["ans"]
        demo_json.append(dict(
            id=it["id"], image=f"img/q/{it['id']}.jpg", drone=f"img/q/{it['id']}_drone.jpg", q=short_q(it),
            truth=it["answer"], why=why_text(it, qi),
            answers=[dict(m=short(m), a=said(ans.loc[m]), ok=bool(ans.loc[m].correct),
                          say=clean_raw(ans.loc[m].raw, 420)) for m in order if m in ans.index]))
        demo_tpl.append(f'<template id="dp-{esc(it["id"])}">{qi["profile"]}</template>')
    demo = ""
    if demo_q:
        thumbs = "".join(f'<button class="thumb" type="button" aria-label="example {k + 1}"><img src="img/q/'
                         f'{esc(q["it"]["id"])}.jpg" alt=""></button>' for k, q in enumerate(demo_q))
        demo = (
            '<div class="demo rv" id="demo"><div class="left"><div class="stage"><img class="cam" '
            'alt="what the model sees"><img class="drone" alt="what the drone really sees"><span class="tag"></span>'
            '<div class="bubble"></div></div><div class="truthbox"><div><span class="muted small">Truth</span>'
            '<div class="ans"></div><div class="why"></div></div><div class="prof"></div></div></div>'
            '<div class="side"><ol class="steps"><li><b>1</b>Picture</li><li><b>2</b>Models answer</li>'
            '<li><b>3</b>Geometry</li><li><b>4</b>Score</li></ol><div class="answers"></div>'
            '<div class="hint">Tap a model to read its reasoning</div>'
            '<div class="said" hidden></div><div class="score"><b></b><span class="lbl muted small"></span></div></div>'
            f'<div class="demo-nav"><div class="thumbs">{thumbs}</div><button class="pbtn" id="replay" type="button">'
            '↻ Replay</button></div></div>'
            '<script type="application/json" id="demo-data">'
            + json.dumps(demo_json).replace("</", "<\\/") + "</script>" + "".join(demo_tpl))

    # ---- question explorer
    explorer = ""
    if qs:
        cards, tpls = [], []
        by_ans = {a: sorted([q for q in qs if q["it"]["answer"] == a], key=lambda q: q["frac"]) for a in ("no", "yes")}
        mixed = [q for pair in zip(by_ans["no"], by_ans["yes"]) for q in pair]          # hardest first, yes and no
        mixed += [q for q in qs if q not in mixed]
        for q in mixed:
            it, ans, qi = q["it"], q["ans"], qinfo[q["it"]["id"]]
            region = "him" if it["split"] == "him_test" else "nl"
            where = "Himalaya" if region == "him" else "Netherlands"
            badge_tip = tip(f"{q['k']} of {q['n']} models right")
            cards.append(
                f'<button class="q" type="button" data-q="{esc(it["id"])}" data-region="{region}" '
                f'data-answer="{esc(it["answer"])}"><div class="im"><img src="img/q/{esc(it["id"])}.jpg" '
                f'alt="camera view" loading="lazy"><span class="badge"{badge_tip}>'
                f'{q["k"]}/{q["n"]} ✓</span></div><div class="b"><span class="qt">{esc(short_q(it))}</span>'
                f'<span class="tr">truth: {esc(it["answer"])}</span></div></button>')
            achips = "".join(
                f'<button class="chip-a in scored {"ok" if ans.loc[m].correct else "no"}" type="button">'
                f'<span class="nm">{esc(short(m))}</span><span class="an">{esc(said(ans.loc[m]))}</span>'
                f'<span class="vd" aria-label="{"right" if ans.loc[m].correct else "wrong"}">'
                f'{"✓" if ans.loc[m].correct else "✗"}</span><span class="say" hidden>{esc(clean_raw(ans.loc[m].raw))}'
                f'</span></button>' for m in order if m in ans.index)
            cam_txt = "sees" if it["cam_vis"] else "does not see"
            tpls.append(
                f'<template id="q-{esc(it["id"])}" data-title="{esc(where + " · " + short_q(it))}">'
                f'<div class="pics"><div><img src="img/q/{esc(it["id"])}.jpg" alt="camera view"><div class="cap">'
                f'What the models saw (the camera {cam_txt} the person)</div></div><div><img src="img/q/'
                f'{esc(it["id"])}_drone.jpg" alt="drone view"><div class="cap">What the drone really sees</div></div></div>'
                f'<div class="truthrow"><div><div class="muted small">Truth</div><div class="ans">{esc(it["answer"])}'
                f'</div><div class="why">{esc(why_text(it, qi))}</div></div><div>{qi["profile"]}</div></div>'
                f'<div class="muted small">{q["k"]} of {q["n"]} models right · tap one to read its reasoning</div>'
                f'<div class="dlg-answers">{achips}</div><div class="said" hidden style="margin-top:8px"></div>'
                f'<details><summary>Show the exact prompt</summary><p class="small muted" style="white-space:pre-line">'
                f'{esc(it["question"])}</p></details></template>')
        explorer = (
            '<div class="filters"><span class="seg"><button data-f="region" data-v="all" aria-pressed="true">All'
            '</button><button data-f="region" data-v="nl" aria-pressed="false">Netherlands</button>'
            '<button data-f="region" data-v="him" aria-pressed="false">Himalaya</button></span>'
            '<span class="seg"><button data-f="answer" data-v="all" aria-pressed="true">Any</button>'
            '<button data-f="answer" data-v="yes" aria-pressed="false">Visible</button>'
            '<button data-f="answer" data-v="no" aria-pressed="false">Blocked</button></span></div>'
            f'<div class="qgrid">{"".join(cards)}</div><div class="more-row"><button class="pbtn" id="qmore" '
            f'type="button">Show all</button></div>{"".join(tpls)}')

    # ---- why models fail: cross-model charts (shared questions)
    lab = {m: short(m) for m in order}
    yes_chart = (legend([("drone CAN see the person", "--s1"), ("view is BLOCKED", "--s2")]) +
                 dots([(lab[m], [st[m]["yes_can"], st[m]["yes_blk"]]) for m in order],
                      [("says yes when it can see", "--s1"), ("says yes when blocked", "--s2")]) +
                 table(["model", "says yes when it can see", "says yes when blocked"],
                       [[lab[m], pct(st[m]["yes_can"]), pct(st[m]["yes_blk"])] for m in order]))
    cam_chart = (legend([("camera sees the person", "--s1"), ("camera does not", "--s2")]) +
                 dots([(lab[m], [st[m]["cam_yes"], st[m]["cam_no"]]) for m in order],
                      [("says yes, camera sees", "--s1"), ("says yes, camera does not", "--s2")]) +
                 table(["model", "says yes when camera sees", "when camera does not"],
                       [[lab[m], pct(st[m]["cam_yes"]), pct(st[m]["cam_no"])] for m in order]))
    ivt_chart = (legend([("from the photo", "--s1"), ("from the exact height table (text only)", "--s2")]) +
                 dots([(lab[m], [st[m]["acc"][0], st[m]["text"]]) for m in order],
                      [("photo", "--s1"), ("height table", "--s2")], xlo=0.3, refs=[(0.5, "chance")]) +
                 table(["model", "photo", "height table"], [[lab[m], pct(st[m]["acc"][0]), pct(st[m]["text"])]
                                                            for m in order]))
    him_models = [m for m in order if st[m]["him"] and st[m]["n_him"] >= 0.9 * n_shared_h]   # finished only
    him_chart = ""
    if him_models:
        him_chart = (legend([("Netherlands", "--s1"), ("Himalaya (unseen region)", "--s2")]) +
                     dots([(lab[m], [st[m]["acc"][0], st[m]["him"][0]]) for m in him_models],
                          [("Netherlands", "--s1"), ("Himalaya", "--s2")], xlo=0.3, refs=[(0.5, "chance")]) +
                     table(["model", "Netherlands", "Himalaya", "Himalaya 95% CI"],
                           [[lab[m], pct(st[m]["acc"][0]), pct(st[m]["him"][0]),
                             f"{pct(st[m]['him'][1])}–{pct(st[m]['him'][2])}"] for m in him_models]))

    # are models just using the drone's height? accuracy where the altitude rule is right vs wrong
    height_chart, height_note = "", ""
    if len(alt_ok):
        hm_ = [m for m in order if st[m]["rw"] is not None]
        ser = [("altitude rule right", "--s1"), ("altitude rule wrong", "--s2")]
        height_chart = (legend(ser) +
                        dots([(lab[m], [st[m]["rr"], st[m]["rw"]]) for m in hm_], ser, xlo=0.2,
                             refs=[(0.5, "chance")]) +
                        table(["model", "rule right", "rule wrong"],
                              [[lab[m], pct(st[m]["rr"]), pct(st[m]["rw"])] for m in hm_]))
        bw = max(hm_, key=lambda m: st[m]["rw"])
        height_note = (f"The rule “a higher drone sees more” is right on {int(alt_ok.sum())} of {len(alt_ok)} questions. "
                       f"A model that reads the picture does as well where the rule is wrong (orange) as where it is "
                       f"right (blue). Most models drop to chance or below where height misleads; "
                       f"{short(bw)} stays at {pct(st[bw]['rw'], 0)}.")

    # does size help? one family (Qwen3-VL Instruct), 2B to 32B, same prompt and questions
    ladder = [m for m in ("qwen3-vl-2b", "qwen3-vl-4b", "qwen3-vl-8b", "qwen3-vl-30b-a3b", "qwen3-vl-32b")
              if m in st and st[m]["n"] >= n_shared]
    size_chart, size_note = "", ""
    if len(ladder) >= 3:
        lname = {m: lab[m] + (" (3B active)" if m.endswith("a3b") else "") for m in ladder}
        hv = {m: st[m]["him"][0] if st[m]["him"] and st[m]["n_him"] >= 0.9 * n_shared_h else None for m in ladder}
        ser = [("Netherlands", "--s1"), ("Himalaya", "--s2")]
        size_chart = (legend(ser) +
                      dots([(lname[m], [st[m]["acc"][0], hv[m]]) for m in ladder], ser, xlo=0.3,
                           refs=[(0.5, "chance"), (rule_acc, "altitude rule")]) +
                      table(["model", "Netherlands", "95% CI", "Himalaya", "says yes when blocked"],
                            [[lname[m], pct(st[m]["acc"][0]), f"{pct(st[m]['acc'][1])}–{pct(st[m]['acc'][2])}",
                              pct(hv[m]), pct(st[m]["yes_blk"])] for m in ladder]))
        accs = [st[m]["acc"][0] for m in ladder]
        size = {"qwen3-vl-2b": "2B", "qwen3-vl-4b": "4B", "qwen3-vl-8b": "8B", "qwen3-vl-30b-a3b": "30B",
                "qwen3-vl-32b": "32B"}
        size_note = (f"Qwen3-VL from {size[ladder[0]]} to {max((size[m] for m in ladder), key=lambda s: int(s[:-1]))} "
                     f"parameters, same prompt and questions: {pct(min(accs), 0)} to {pct(max(accs), 0)} in the "
                     f"Netherlands, against {pct(rule_acc, 0)} for the altitude rule.")

    # accuracy by angle and by evidence size: the leader, the base model and our fine-tunes (each on all it answered)
    picks = []
    for m, c in ((order[0] if order else None, "--s1"), ("qwen3-vl-8b", "--s2"), ("qwen3-vl-8b-ft", "--s3"),
                 ("qwen3-vl-8b-ft-mix", "--s4")):
        if m in st and m not in [p for p, _ in picks]:
            picks.append((m, c))
    angle_series, angle_rows = [], []
    for m, c in picks:
        g = t1_all[t1_all.model == m]
        pts = [bootstrap_ci(g[g.theta_bin == b]) if (g.theta_bin == b).sum() >= 8 else None for b in BINS]
        angle_series.append((lab[m], c, pts))
        angle_rows.append([lab[m]] + [pct(p[0]) if p else "–" for p in pts])
    angle_chart = (legend([(n, c) for n, c, _ in angle_series]) +
                   line_chart([f"{b}°" for b in BINS], angle_series, refs=[(0.5, "chance 50%")]) +
                   table(["model"] + [f"{b}°" for b in BINS], angle_rows))
    evidence = ""
    if "gap_px" in t1_all.columns and t1_all.gap_px.notna().any():
        gbins, gnames = [(8, 10), (10, 14), (14, 25), (25, 1e9)], ["8-10 px", "10-14 px", "14-25 px", "25+ px"]
        es, er = [], []
        for m, c in picks:
            g = t1_all[t1_all.model == m]
            pts = []
            for lo, hi in gbins:
                gb = g[(g.gap_px >= lo) & (g.gap_px < hi)]
                ok = min((gb.answer == "yes").sum(), (gb.answer == "no").sum()) >= 6
                pts.append(balanced_ci(gb) if ok else None)
            es.append((lab[m], c, pts))
            er.append([lab[m]] + [pct(p[0]) if p else "–" for p in pts])
        evidence = (legend([(n, c) for n, c, _ in es]) + line_chart(gnames, es, refs=[(0.5, "chance 50%")]) +
                    table(["model"] + gnames, er))

    # probes (all items each model answered)
    pr = []
    for m in order:
        s = summarize_model(nl[nl.model == m])
        pr.append([lab[m], pct(s["twins"].get("pair_acc")), pct(s["twins"].get("flip_rate")),
                   pct(s["consistency"].get("ladder_violation_rate")), pct(s["consistency"].get("sym_mismatch_rate"))])
    probes = ('<table class="plain"><tr><th>model</th><th>both twins right (chance 25%)</th><th>answer changes between '
              'twins (should be 100%)</th><th>height ladders with an impossible answer</th><th>two-way questions '
              'answered differently</th></tr>' + "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>"
                                                         for r in pr) + "</table>")

    # what makes an item hard (pooled over scored models)
    from sightline.metrics import difficulty_map
    terms = {"theta90": "camera-drone angle (per 90°)", "log_margin": "height margin (log m)",
             "dist_km": "drone-person distance (per km)", "agl100": "drone height (per 100 m)",
             "conflict": "camera and drone disagree", "log_gap_px": "size of the deciding gap (log px)"}
    dm = [r for r in difficulty_map(nl[nl.model.isin(models) & ~nl.model.str.startswith("human:")]) if r["term"] in terms]
    difficulty = ""
    if dm:
        difficulty = (coef_chart([(terms[r["term"]], r["coef"], r["se"]) for r in dm]) +
                      table(["setting", "effect on log-odds of a correct answer", "95% CI", "p"],
                            [[terms[r["term"]], f"{r['coef']:+.2f}", f"{r['coef'] - 1.96 * r['se']:+.2f} to "
                              f"{r['coef'] + 1.96 * r['se']:+.2f}", f"{r['p']:.3f}"] for r in dm]))

    # fine-tuning: base vs our LoRAs, full test sets
    ft = ""
    fts = [m for m in ("qwen3-vl-8b", "qwen3-vl-8b-ft", "qwen3-vl-8b-ft-mix") if m in st]
    if len(fts) >= 2:
        rows_ft, tab_ft = [], []
        for split, title in (("nl_test", "Netherlands, unseen tiles"), ("him_test", "Himalaya, unseen region")):
            if split not in dfs:
                continue
            d = t1(dfs[split])
            vals = [bootstrap_ci(d[d.model == m])[0] if (d.model == m).any() else None for m in fts]
            rows_ft.append((title, vals))
            tab_ft.append([title] + [pct(v) for v in vals])
        ser = [(lab[m] if m != "qwen3-vl-8b" else "Qwen3-VL-8B before fine-tuning", c)
               for m, c in zip(fts, ("--s1", "--s2", "--s3"))]
        ft = (legend(ser) + dots(rows_ft, ser, xlo=0.3, refs=[(0.5, "chance")]) +
              table(["test set"] + [n for n, _ in ser], tab_ft))

    # incident briefs vs template questions
    briefs = ""
    bitems, bdir = data / "nl_test" / "briefs.jsonl", res / "nl_test_briefs"
    if bitems.exists() and bdir.exists() and any(bdir.glob("*.jsonl")):
        bdf = load_results(bitems, sorted(bdir.glob("*.jsonl")))
        brows, bt = [], []
        for m in order:
            g = bdf[bdf.model == m]
            tm = nl[(nl.model == m) & nl.id.isin(set(g.brief_of))] if len(g) else []
            if len(g) == 0 or len(tm) < 20:
                continue
            a, b = bootstrap_ci(tm)[0], bootstrap_ci(g)[0]
            brows.append((lab[m], [a, b]))
            bt.append([lab[m], len(g), pct(a), pct(b)])
        if brows:
            ser = [("template question", "--s1"), ("LLM-written incident brief", "--s2")]
            briefs = (legend(ser) + dots(brows, ser, xlo=0.3, refs=[(0.5, "chance")]) +
                      table(["model", "items", "template", "brief"], bt))


    # ---- numbers for the page
    n_items = sum(1 for _ in open(data / "nl_test" / "items.jsonl")) + sum(1 for _ in open(data / "him_test" / "items.jsonl"))
    logs = {s: json.load(open(data / s / "build_log.json")) for s in ("nl_test", "him_test", "train")
            if (data / s / "build_log.json").exists()}
    dis = max(l["solver_disagreement_rate"] for l in logs.values())
    top = order[0] if order else None
    beat = [m for m in order if st[m]["acc"][1] > rule_acc]
    rule_name = RULES[best_rule.split(":")[1]].split(": ")[1] if best_rule else ""
    if top and not beat:
        verdict_line = (f'No model clearly beats a rule that never looks at the picture.<br><span>Best model '
                        f'{pct(st[top]["acc"][0], 0)} · rule “{esc(rule_name)}” {pct(rule_acc, 0)}</span>')
    elif top:
        verdict_line = (f'{len(beat)} of {len(order)} models beat a rule that never looks at the picture. '
                        f'<span>The best, {esc(short(top))}, gets {pct(st[top]["acc"][0], 0)}.</span>')
    else:
        verdict_line = ""

    # findings: big number on a tile, explanation and chart on click
    facts, fact_tpl = [], []

    def fact(fid, big, small, text, chart):
        facts.append(f'<button class="fact" type="button" data-panel="{fid}" aria-expanded="false"><b>{esc(big)}</b>'
                     f'<span>{esc(small)}</span></button>')
        fact_tpl.append(f'<template id="{fid}"><p>{esc(text)}</p>{chart}</template>')

    blk = [st[m]["yes_blk"] for m in order if st[m]["yes_blk"] is not None]
    if blk:
        fact("f-yes", pct(float(np.median(blk)), 0), "of blocked views still get a “yes” from the typical model",
             "The right answer for all of these is no. Each row is a model: how often it says yes when the drone can "
             "see (blue) and when a hill or building is in the way (orange). No gap means no skill.", yes_chart)
    txt = [m for m in order if st[m]["text"] is not None]
    if txt:
        m = max(txt, key=lambda m: st[m]["text"] - st[m]["acc"][0])
        fact("f-see", f"{pct(st[m]['text'], 0)} vs {pct(st[m]['acc'][0], 0)}",
             "right from the numbers vs from the picture",
             f"Given the exact ground heights as text, {short(m)} works the answer out. From the photo of the same "
             f"terrain it can't. The models can reason; they can't see.", ivt_chart)
    if "qwen3-vl-8b" in st and "qwen3-vl-8b-ft" in st and st["qwen3-vl-8b"]["full"] and st["qwen3-vl-8b-ft"]["full"]:
        fact("f-ft", f"{pct(st['qwen3-vl-8b']['full'][0], 0)} → {pct(st['qwen3-vl-8b-ft']['full'][0], 0)}",
             "after training an 8B model on our data",
             "Qwen3-VL-8B before and after a LoRA fine-tune on SightLine training items, scored on terrain it never "
             "saw. Most of the gain is the altitude cue: on questions where “a higher drone sees more” is the wrong "
             f"guess it gets {pct(st['qwen3-vl-8b-ft']['rw_full'][0], 0) if st['qwen3-vl-8b-ft']['rw_full'] else '–'}"
             ", about chance. In the Himalaya it stays at chance.", ft)
    hm = [m for m in order if st[m]["him"] and st[m]["n_him"] >= 0.9 * n_shared_h]
    if hm:
        m = max(hm, key=lambda m: st[m]["him"][0])
        fact("f-him", pct(st[m]["him"][0], 0), "best score in the Himalaya, a region no model was tuned on",
             "Chamoli, Uttarakhand: different country, data and scale. Chance is 50%.", him_chart)

    deep = [("Are models just using the drone's height?", height_note, height_chart),
            ("Does a bigger model help?", size_note, size_chart),
            ("Do models copy the camera's view?", "How often each model says yes when the camera sees the person vs "
             "when it doesn't. The truth is about half yes in both, so a gap means it reports the camera.", cam_chart),
            ("Accuracy as the drone moves away from the camera", "Shaded bands: 95% intervals.", angle_chart),
            ("Does a clearer picture help?", "Balanced accuracy by how many pixels separate the sight line from the "
             "ground where the answer is decided.", evidence),
            ("Consistency checks", "Twins: drone just below vs just above the height it needs. Ladders: once seen, a "
             "higher drone must still see. Two-way: the same pair asked from both ends.", probes),
            ("What makes a question hard?", "Effect of each setting on the odds of a right answer, pooled over "
             "models. Left of zero = harder.", difficulty),
            ("Does realistic wording change the answer?", "Template question vs an LLM-written incident brief with "
             "the same picture and answer.", briefs)]
    deep_html = "".join(f'<details><summary>{esc(t)}</summary><div class="body"><p>{esc(p)}</p>{c}</div></details>'
                        for t, p, c in deep if c)

    icon = {"search": '<svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="6.5"/><path d="M20.5 20.5l-4.8-4.8"/></svg>',
            "radio": '<svg viewBox="0 0 24 24"><circle cx="12" cy="9" r="1.6"/><path d="M12 10.6V21M8.5 21h7M7.5 4.5a6.4 '
                     '6.4 0 0 0 0 9M16.5 4.5a6.4 6.4 0 0 1 0 9M4.6 2a10 10 0 0 0 0 14M19.4 2a10 10 0 0 1 0 14"/></svg>',
            "eye": '<svg viewBox="0 0 24 24"><path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z"/>'
                   '<circle cx="12" cy="12" r="3"/></svg>'}
    why_cards = [("search", "Search and rescue", "Can the drone see the missing hiker from where it hovers?",
                  "Teams plan where to fly so the drone keeps a person in view. A wrong “yes” parks the drone where a "
                  "ridge hides them."),
                 ("radio", "Radio relays", "Will the relay drone reach the team down in the valley?",
                  "After floods and earthquakes, drones carry radio relays. Radio needs a clear line; a model that "
                  "ignores the hills puts the relay where the signal can't reach."),
                 ("eye", "Flight safety", "Can the pilot still see the drone behind that hill?",
                  "Rules often require the pilot to keep the drone in sight. Over real terrain that is the same "
                  "question.")]
    why_html = "".join(f'<button class="card" type="button" aria-expanded="false"><div class="ic">{icon[i]}</div>'
                       f'<h3>{esc(t)}</h3><p>{esc(q)}</p><div class="more" hidden>{esc(more)}</div>'
                       f'<span class="plus">More</span></button>' for i, t, q, more in why_cards)

    method_more = (
        "Solver A walks the exact triangulated surface, checking every grid crossing (no sampling step can skip a "
        "peak), with earth curvature. Solver B ray-casts the same mesh (Open3D). Solver C renders the view from the "
        "drone and checks the person's pixel. A question is kept only if all three agree, the drone is at least 5 m "
        "(Himalaya 15 m) from the height where the answer flips, and the picture shows the answer: where it is "
        "decided, the sight line passes above or through the surface by at least 5 m (Himalaya 30 m) and 8 pixels. "
        "Our first version lacked that last rule; its “no” answers turned on bumps about 2 pixels tall, so no one "
        "could read them. Build logs: " + "; ".join(f"{k}: {v['scenes']:,} scenes, {100 * v['solver_disagreement_rate']:.3f}% "
                                                    f"disagreement" for k, v in logs.items()) + ".")

    nav = "".join(f'<a href="#{i}">{t}</a>' for i, t in (("demo-sec", "Demo"), ("why", "Why"), ("results", "Results"),
                                                         ("explore", "Questions"), ("method", "Method")))
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SightLine: can AI see what a drone sees?</title><style>{(ASSETS / "site.css").read_text()}</style></head>
<body>
<nav class="pill-nav" aria-label="sections"><a class="brand" href="#top">SightLine</a>{nav}</nav>
<main id="top">
<section class="hero" id="demo-sec">
<p class="eyebrow">Innodata AI Hackathon 2026 · Track 2</p>
<h1>Can AI see what<br>a drone sees?</h1>
<p class="lede">Drones are getting AI eyes. We test whether those eyes know what the drone can actually see.
<b>Real terrain. Answers proven by geometry.</b></p>
{demo}
<div class="strip rv"><div><b>{n_items:,}</b><span>questions on real terrain</span></div>
<div><b>{len(order)}</b><span>open models tested</span></div>
<div><b>2</b><span>continents</span></div>
<div><b>3</b><span>independent solvers per answer</span></div></div>
</section>

<section id="why">
<h2 class="rv">Why this matters.</h2>
<p class="lede rv">Vision models are being pitched as the eyes of drones. Nobody had checked whether they know what a
drone can see from where it is, rather than what its camera shows.</p>
<div class="gap-card rv"><div class="card"><div class="muted small">Other benchmarks ask</div>
<div class="big">What's in the picture?</div></div>
<div class="card"><div class="muted small">SightLine asks</div><div class="big">What can the drone see from there?</div></div></div>
<div class="why-grid rv">{why_html}</div>
</section>

<section id="results">
<h2 class="rv">How the models did.</h2>
<p class="headline rv">{verdict_line}</p>
{leaderboard}
<div class="facts rv">{"".join(facts)}</div><div class="fact-panel" id="fact-panel" hidden></div>{"".join(fact_tpl)}
<div class="deep rv">{deep_html}</div>
</section>

<section id="explore">
<h2 class="rv">Try it yourself.</h2>
<p class="lede rv">Open any question: what the camera saw, what the drone really saw, and every model's answer.</p>
{explorer}
</section>

<section id="method">
<h2 class="rv">Every answer, proven.</h2>
<p class="lede rv">Three independent methods compute each answer from the terrain. A question is kept only when all
three agree and the picture visibly shows the answer.</p>
<div class="solvers rv">
<div class="card"><div class="n">1 · Grid walk</div><p>Checks every point where the line crosses the terrain grid.</p></div>
<div class="card"><div class="n">2 · Ray cast</div><p>Fires the sight line through a 3D mesh of the same surface.</p></div>
<div class="card"><div class="n">3 · Rendered view</div><p>Renders the drone's own view and checks the person's pixel.</p></div>
<div class="agree"><div><b>{100 * dis:.2f}%</b><span class="small">disagreement in kept questions</span></div></div></div>
<p class="center rv" style="margin-top:18px"><button class="pbtn" id="method-more-btn" type="button">How exactly?</button></p>
<p class="method-more" id="method-more" hidden>{esc(method_more)}</p>
</section>
</main>
<footer>SightLine · Innodata AI Hackathon 2026, Track 2 · Terrain and imagery: AHN4 and PDOK aerial photos
(Netherlands), Copernicus GLO-30 and Sentinel-2 (Himalaya). Sources and licences are listed in the README.</footer>
<dialog id="qdlg" aria-label="question"><div class="dlg-head"><span class="t"></span>
<button class="pbtn" id="qprev" type="button" aria-label="previous question">‹</button>
<button class="pbtn" id="qnext" type="button" aria-label="next question">›</button>
<button class="pbtn" id="qclose" type="button">Done</button></div><div class="dlg-body"></div></dialog>
<div id="tip" role="tooltip"></div>
<script>{(ASSETS / "site.js").read_text()}</script></body></html>"""
    (site / "index.html").write_text(page)
    print("wrote", site / "index.html", f"({len(order)} models, {len(qs)} questions, {len(demo_q)} in the demo)")


if __name__ == "__main__":
    main()
