"""Turn a labelled scene into benchmark items (questions + exact answers + difficulty knobs).

Answers come only from the solver labels on the scene (or from `verify`, which re-runs the solvers at a new
drone height). Question wording never contains the words visible / blocked / hidden / obstructed.
"""
from __future__ import annotations

import numpy as np

from sightline.los import surface_profile

CTX = {
    "oblique": ("The image is an aerial view of real terrain. A drone (red quadcopter, labelled DRONE) is hovering "
                "{agl:.0f} m above the ground; the dashed line drops from the drone straight down to the ground "
                "below it. Yellow pins mark people standing on the ground at targets A, B, C and D."),
    "topdown": ("The image is a map of real terrain seen from straight above (north is up), with contour lines "
                "every {contour:.0f} m. A drone (red quadcopter, labelled DRONE) is hovering {agl:.0f} m above the "
                "ground at the marked spot. Yellow circles mark people standing on the ground at targets A, B, C "
                "and D."),
}
RULE = ("It can see a person only if the straight line between the drone and the person's eyes passes above the "
        "ground and all buildings in between. Trees do not count: ignore them.")
Q = {
    "T1": "Question: can the drone see the person at target {L}? " + RULE +
          "\nReply with yes or no. Finish with a final line 'Answer: yes' or 'Answer: no'.",
    "sym": "Question: the person at target {L} looks up toward the drone. Can they see it? They can only if the "
           "straight line between their eyes and the drone passes above the ground and all buildings in between. "
           "Trees do not count: ignore them.\nReply with yes or no. Finish with a final line 'Answer: yes' or 'Answer: no'.",
    "T2": "Question: which of the people at targets A, B, C and D can the drone see? " + RULE +
          "\nList every target the drone can see, or none. Finish with a final line like 'Answer: A, C' or "
          "'Answer: none'.",
    "T4": "Question: the drone stays above the same spot but may change its height. What is the lowest of these "
          "heights above the ground at which it can see the person at target {L}: {heights}? "
          + RULE + " If it cannot see them at any of these heights, say none.\nFinish with a final line like "
          "'Answer: {example}' or 'Answer: none'.",
}
TEXT_Q = ("A drone hovers {dz:.1f} m above sea level. A person stands at target {L}, {D:.0f} m away horizontally; "
          "their eyes are {tz:.1f} m above sea level. The table gives the highest surface point (ground or "
          "buildings) along the straight line from the drone to the person, in {step:.0f} m steps measured from "
          "the drone.\n\nfrom_m | to_m | highest_surface_m\n{rows}\n\nQuestion: can the drone see the person? "
          + RULE + "\nReply with yes or no. Finish with a final line 'Answer: yes' or 'Answer: no'.")


def gap_at(s: dict, t: dict, agl: float) -> tuple[float, float]:
    """Evidence gap (m, px) for target t with the drone at height agl (see scene.evidence)."""
    from sightline.render import Cam
    from sightline.scene import evidence
    dz0 = s["drone"]["ground"][2]
    return evidence(Cam(**s["camera"]["cam"]), t["eye"], s["drone"]["xy"], dz0 + agl, dz0 + t["h_star"],
                    t["block_frac"])


def legible_at(s: dict, t: dict, agl: float, cfg: dict) -> bool:
    """Would the picture plainly show the answer for target t with the drone at height agl?"""
    if not cfg.get("legible"):
        return True
    from sightline.scene import legible
    return legible(*gap_at(s, t, agl), cfg)


def margin_tier(m: float, cfg: dict) -> str:
    a = abs(m)
    for tier in ("hard", "medium", "easy"):
        lo, hi = cfg["margins"][tier]
        if lo <= a < hi:
            return tier
    return "below_min"


def text_profile(p, drone_xyz, tgt_xyz, step: float) -> list[list[float]]:
    """[[from_m, to_m, highest_surface_m], ...] along the drone -> target line, binned by distance from the drone."""
    d = float(np.hypot(tgt_xyz[0] - drone_xyz[0], tgt_xyz[1] - drone_xyz[1]))
    s_bp, _ = surface_profile(p.dsm, p.cell, drone_xyz[:2], tgt_xyz[:2])
    s = np.unique(np.concatenate([s_bp, np.linspace(0, 1, int(d / (0.25 * p.cell)) + 2)]))
    from sightline.terrain import height_at
    h = height_at(p.dsm, p.cell, drone_xyz[0] + s * (tgt_xyz[0] - drone_xyz[0]),
                  drone_xyz[1] + s * (tgt_xyz[1] - drone_xyz[1]))
    dist = s * d
    rows = []
    for a in np.arange(0, d, step):
        b = min(a + step, d)
        sel = (dist >= a) & (dist <= b)
        rows.append([float(a), float(round(b, 1)), float(round(h[sel].max(), 1))])
    return rows


def text_profile_answer(rows, drone_z: float, target_z: float) -> str:
    """What the table itself implies: 'yes' iff every bin's highest point is below the line at the bin centre."""
    d = rows[-1][1]
    for a, b, hmax in rows:
        c = (a + b) / 2
        if hmax >= drone_z + (c / d) * (target_z - drone_z):
            return "no"
    return "yes"


def _knobs(s, t, cfg, view, agl, margin):
    return dict(theta=round(s["theta"], 1), margin=round(abs(margin), 1), margin_tier=margin_tier(margin, cfg),
                dist=round(float(np.hypot(t["xy"][0] - s["drone"]["xy"][0], t["xy"][1] - s["drone"]["xy"][1])), 1),
                agl=round(agl, 1), view=view, pitch=round(s["camera"]["pitch"], 1),
                cam_vis=t["cam_vis"] if view == "oblique" else None, block_type=t.get("block_type"),
                **_gap_knobs(s, t, agl))


def _gap_knobs(s, t, agl):
    if "block_frac" not in t or "h_star" not in t:
        return {}
    gm, gp = gap_at(s, t, agl)
    return dict(gap_m=round(gm, 2), gap_px=round(gp, 1))


def make_items(s: dict, p, cfg: dict, rng: np.random.Generator, verify=None, variants=("oblique", "topdown", "text"),
               contour_m: float = 5.0, text_step: float = 25.0) -> list[dict]:
    """All items for one labelled scene. `verify(target, agl) -> bool | None` re-runs the three solvers at a new
    drone height and returns the agreed visibility, or None if they disagree."""
    sid = s["scene_id"]
    agl0 = s["drone"]["agl"]
    ok = [t for t in s["targets"] if t["ok"]]
    out = []

    def item(qtype, view, t, question, answer, agl, margin, probe=None, group=None, **extra):
        lab = t["label"] if t else "all"
        it = dict(id=f"{sid}-{qtype}-{lab}-{view}-{probe or 'base'}-{agl:.0f}", scene_id=sid, patch=s["patch"],
                  qtype=qtype, variant=view, probe=probe, probe_group=group, target=t["label"] if t else None,
                  question=question, answer=answer,
                  image_spec=None if view == "text" else dict(view=view, agl=round(agl, 1)),
                  drone_vis=(answer == "yes") if qtype == "T1" else None,
                  knobs=_knobs(s, t or ok[0], cfg, view, agl, margin), **extra)
        out.append(it)
        return it

    def ctx(view, agl):
        return CTX[view].format(agl=agl, contour=contour_m)

    for t in ok:
        yn = "yes" if t["drone_vis"] else "no"
        for view in variants:
            if view == "text":
                rows = text_profile(p, s["drone"]["xyz"], t["eye"], text_step)
                dz, tz = s["drone"]["xyz"][2], t["eye"][2]
                if text_profile_answer(rows, dz, tz) != yn:
                    continue
                d = rows[-1][1]
                q = TEXT_Q.format(dz=dz, L=t["label"], D=d, tz=tz, step=text_step,
                                  rows="\n".join(f"{a:.0f} | {b:.0f} | {h:.1f}" for a, b, h in rows))
                item("T1", "text", t, q, yn, agl0, t["margin"], profile=rows, drone_z=dz, target_z=tz)
            else:
                item("T1", view, t, ctx(view, agl0) + "\n" + Q["T1"].format(L=t["label"]), yn, agl0, t["margin"])
    if len(ok) == 4:
        vis = sorted(t["label"] for t in ok if t["drone_vis"])
        for view in [v for v in variants if v != "text"]:
            item("T2", view, None, ctx(view, agl0) + "\n" + Q["T2"], ", ".join(vis) if vis else "none", agl0,
                 min(abs(t["margin"]) for t in ok))
    if not ok:
        return out

    mmin = cfg["margins"]["min"]
    heights = cfg["ladder_heights"]
    lo, hi = cfg["agl_range"]

    # T4: lowest decisive height
    order = [ok[i] for i in rng.permutation(len(ok))]
    for t in sorted(order, key=lambda t: t["h_star"] <= heights[0])[:2]:      # prefer targets that need some height
        if all(abs(a - t["h_star"]) >= mmin and legible_at(s, t, a, cfg) for a in heights):
            good = [a for a in heights if a > t["h_star"]]
            ans = f"{good[0]} m" if good else "none"
            ctx4 = CTX["oblique"].replace("is hovering {agl:.0f} m above the ground; the", "is shown at its hover "
                                          "spot; the").format(agl=agl0)
            hs = [f"{a} m" for a in heights]
            q4 = Q["T4"].format(L=t["label"], heights=", ".join(hs[:-1]) + " or " + hs[-1], example=hs[1])
            item("T4", "oblique", t, ctx4 + "\n" + q4, ans, agl0, min(abs(a - t["h_star"]) for a in heights),
                 choices=hs + ["none"])

    # symmetry probe: same pair, asked from the person's side
    t = ok[int(rng.integers(len(ok)))]
    base = next(it for it in out if it["qtype"] == "T1" and it["variant"] == "oblique" and it["target"] == t["label"])
    item("T1", "oblique", t, ctx("oblique", agl0) + "\n" + Q["sym"].format(L=t["label"]), base["answer"], agl0,
         t["margin"], probe="sym", group=base["id"])

    def checked(t, agl, expect):
        if verify is None:
            return True
        return verify(t, agl) == expect

    # altitude twin: just below and just above the critical height, the smallest step (twin_delta_m, up to 4x)
    # at which the picture still shows the answer for both heights
    def twin_delta(t):
        for k in (1.0, 1.5, 2.0, 3.0, 4.0):
            dl = k * cfg["twin_delta_m"]
            if lo <= t["h_star"] - dl and t["h_star"] + dl <= hi and all(
                    legible_at(s, t, t["h_star"] + sg * dl, cfg) for sg in (-1, 1)):
                return dl
        return None
    cands = [t for t in ok if twin_delta(t) is not None]
    if cands:
        t = cands[int(rng.integers(len(cands)))]
        delta = twin_delta(t)
        pair = [(t["h_star"] - delta, "no"), (t["h_star"] + delta, "yes")]
        if all(checked(t, a, ans == "yes") for a, ans in pair):
            g = f"{sid}-twin-{t['label']}"
            for a, ans in pair:
                item("T1", "oblique", t, ctx("oblique", a) + "\n" + Q["T1"].format(L=t["label"]), ans, a,
                     delta, probe="twin_alt", group=g)

    # altitude ladder: same pair at 30/60/90/120 m
    if rng.random() < cfg["ladder_frac"]:
        cands = [t for t in ok if all(abs(a - t["h_star"]) >= mmin for a in heights)
                 and heights[0] < t["h_star"] < heights[-1]]
        if cands:
            t = cands[int(rng.integers(len(cands)))]
            if all(checked(t, a, a > t["h_star"]) for a in heights):
                g = f"{sid}-ladder-{t['label']}"
                for a in heights:
                    item("T1", "oblique", t, ctx("oblique", a) + "\n" + Q["T1"].format(L=t["label"]),
                         "yes" if a > t["h_star"] else "no", a, abs(a - t["h_star"]), probe="ladder", group=g)
    return out
