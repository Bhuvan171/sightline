"""Metrics over model results joined with items. All CIs are 95 % bootstraps that resample whole scenes.

python -m sightline.metrics --items data/v1/nl_test/items.jsonl --results results/v1/nl_test/*.jsonl \
    --out results/v1/nl_test/summary.json
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

CHANCE = {"T1": 0.5, "T2": 1 / 16, "T4": 0.2}
THETA_BINS = [(0, 45), (45, 90), (90, 135), (135, 180)]


def load_results(items_path, result_paths) -> pd.DataFrame:
    items = {}
    for l in open(items_path):
        it = json.loads(l)
        k = it.pop("knobs")
        it.update(k)
        items[it["id"]] = it
    rows = []
    for rp in result_paths:
        for l in open(rp):
            r = json.loads(l)
            if r["id"] in items:
                rows.append({**items[r["id"]], **{k: r[k] for k in ("model", "pred", "correct", "blind", "raw")}})
    df = pd.DataFrame(rows)
    if len(df):
        df["theta_bin"] = pd.cut(df["theta"], [0, 45, 90, 135, 180.001], right=False,
                                 labels=[f"{a}-{b}" for a, b in THETA_BINS], include_lowest=True).astype(str)
    return df


def bootstrap_ci(df: pd.DataFrame, col: str = "correct", cluster: str = "scene_id", n: int = 1000,
                 seed: int = 0) -> tuple[float, float, float]:
    if len(df) == 0:
        return float("nan"), float("nan"), float("nan")
    g = df.groupby(cluster)[col].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (n, len(g)))
    boots = s[idx].sum(1) / c[idx].sum(1)
    return float(s.sum() / c.sum()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def accuracy_table(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        m, lo, hi = bootstrap_ci(g)
        ch = float(np.mean([CHANCE[q] for q in g["qtype"]]))
        rows.append(dict(zip(by, key), n=len(g), acc=m, lo=lo, hi=hi, chance=ch, kappa=(m - ch) / (1 - ch),
                         unparsed=float(g["pred"].isna().mean())))
    return pd.DataFrame(rows)


def ego_metrics(df: pd.DataFrame) -> dict:
    """Camera-viewpoint analysis on oblique T1 items, with the four (drone sees?, camera sees?) cells weighted
    equally, so a model that always says "yes" shows no camera effect even though the camera sees most targets.
    skill = P(yes | drone sees) - P(yes | drone does not); camera_reliance = P(yes | camera sees) - P(yes | camera
    does not), each averaged over the other variable's two values."""
    d = df[(df.qtype == "T1") & (df.variant == "oblique") & df.cam_vis.notna()].copy()
    if len(d) == 0:
        return {}
    d["cv"] = d.cam_vis.astype(bool)
    d["dv"] = d.answer == "yes"
    d["say"] = d.pred == "yes"
    cell = {(dv, cv): g for (dv, cv), g in d.groupby(["dv", "cv"])}
    if len(cell) < 4:
        return dict(n=len(d), yes_rate=float(d.say.mean()))
    acc = {k: float(g.correct.mean()) for k, g in cell.items()}
    yes = {k: float(g.say.mean()) for k, g in cell.items()}
    out = dict(n=len(d), yes_rate=float(d.say.mean()),
               n_conflict=int(len(cell[(True, False)]) + len(cell[(False, True)])),
               n_agree=int(len(cell[(True, True)]) + len(cell[(False, False)])),
               acc_agree=(acc[(True, True)] + acc[(False, False)]) / 2,
               acc_conflict=(acc[(True, False)] + acc[(False, True)]) / 2,
               skill=((yes[(True, True)] - yes[(False, True)]) + (yes[(True, False)] - yes[(False, False)])) / 2,
               camera_reliance=((yes[(True, True)] - yes[(True, False)]) + (yes[(False, True)] - yes[(False, False)])) / 2)
    conflict = d[d.dv != d.cv]
    out["camera_follow_rate"] = float((conflict.say == conflict.cv).mean())
    out["ego_gap"] = out["acc_agree"] - out["acc_conflict"]
    return out


def twin_metrics(df: pd.DataFrame) -> dict:
    d = df[df.probe == "twin_alt"]
    pairs = [g for _, g in d.groupby("probe_group") if len(g) == 2]
    if not pairs:
        return {}
    return dict(n_pairs=len(pairs), pair_acc=float(np.mean([g.correct.all() for g in pairs])),
                single_acc=float(d.correct.mean()),
                flip_rate=float(np.mean([g.pred.nunique() == 2 and g.pred.notna().all() for g in pairs])))


def consistency_metrics(df: pd.DataFrame) -> dict:
    """Answers that are wrong whatever the picture shows: non-monotone altitude ladders, asymmetric pairs."""
    out = {}
    lad = []
    for _, g in df[df.probe == "ladder"].groupby("probe_group"):
        p = g.sort_values("agl").pred.tolist()
        seen_yes = False
        bad = False
        for v in p:
            if v == "yes":
                seen_yes = True
            elif v == "no" and seen_yes:
                bad = True
        lad.append(bad)
    if lad:
        out.update(n_ladders=len(lad), ladder_violation_rate=float(np.mean(lad)))
    by_id = df.set_index("id")
    sym = []
    for _, r in df[df.probe == "sym"].iterrows():
        if r.probe_group in by_id.index and r.pred is not None and by_id.loc[r.probe_group, "pred"] is not None:
            sym.append(r.pred != by_id.loc[r.probe_group, "pred"])
    if sym:
        out.update(n_sym=len(sym), sym_mismatch_rate=float(np.mean(sym)))
    return out


def difficulty_map(df: pd.DataFrame) -> list[dict]:
    """Logistic regression of correctness on the difficulty knobs (main T1 oblique items)."""
    import statsmodels.formula.api as smf
    d = df[(df.qtype == "T1") & (df.variant == "oblique") & df.main].copy()
    if len(d) < 50:
        return []
    d["y"] = d.correct.astype(float)
    d["theta90"] = d.theta / 90
    d["log_margin"] = np.log(d.margin.clip(lower=1))
    d["dist_km"] = d.dist / 1000
    d["agl100"] = d.agl / 100
    d["conflict"] = (np.where(d.cam_vis.astype(bool), "yes", "no") != d.answer).astype(float)
    formula = "y ~ theta90 + log_margin + dist_km + agl100 + conflict"
    if "gap_px" in d.columns and d.gap_px.notna().all():          # v2: how many pixels the deciding gap spans
        d["log_gap_px"] = np.log(d.gap_px.clip(lower=1))
        formula += " + log_gap_px"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.logit(formula, d).fit(disp=0)
    except Exception:  # noqa: BLE001
        return []
    return [dict(term=k, coef=float(fit.params[k]), se=float(fit.bse[k]), p=float(fit.pvalues[k]))
            for k in fit.params.index]


def summarize_model(df: pd.DataFrame) -> dict:
    main = df[df.main]
    t1 = main[main.qtype == "T1"]
    return dict(
        n=len(df), overall=bootstrap_ci(main),
        by_qtype=accuracy_table(main, ["qtype", "variant"]).to_dict("records"),
        by_theta=accuracy_table(t1[t1.variant == "oblique"], ["theta_bin"]).to_dict("records"),
        by_tier=accuracy_table(t1[t1.variant == "oblique"], ["margin_tier"]).to_dict("records"),
        ego=ego_metrics(main), twins=twin_metrics(df), consistency=consistency_metrics(df),
        difficulty=difficulty_map(df))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    df = load_results(args.items, args.results)
    out = {}
    for (model, blind), g in df.groupby(["model", "blind"]):
        out[model + (" [blind]" if blind else "")] = summarize_model(g)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1, default=float)
    for m, s in out.items():
        e = s["ego"]
        print(f"{m:45s} acc={s['overall'][0]:.3f} [{s['overall'][1]:.3f},{s['overall'][2]:.3f}] "
              f"cam_follow={e.get('camera_follow_rate')} gap={e.get('ego_gap')}")


if __name__ == "__main__":
    main()
