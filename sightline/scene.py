"""Scene sampling (targets, drone, camera) and labelling with Solvers A, B and C.

Azimuths are compass degrees (0 = north, 90 = east). theta = angle at the target centroid between the
directions to the camera and to the drone, in [0, 180].
"""
from __future__ import annotations

import numpy as np

from sightline.los import critical_height, is_visible
from sightline.render import fit_camera, project
from sightline.terrain import Patch, bare_ground, height_at, obstacle_distance

LABELS = "ABCD"


def compass_az(frm, to) -> float:
    return float(np.degrees(np.arctan2(to[0] - frm[0], to[1] - frm[1])) % 360)


def angle_diff(a: float, b: float) -> float:
    return float(abs((a - b + 180) % 360 - 180))


def evidence(cam, eye, drone_xy, drone_z: float, z_star: float, s_b: float) -> tuple[float, float]:
    """How plainly the picture can show the answer: the signed gap (m) between the sight line and the surface at
    the deciding point (+ = the line passes above it, so the drone sees), and that gap in camera pixels.
    By the definition of the critical height the gap is exactly s_b * (drone_z - z_star)."""
    if not (np.isfinite(z_star) and np.isfinite(s_b)):
        return 1e9, 1e9
    eye = np.asarray(eye, float)
    bxy = eye[:2] + s_b * (np.asarray(drone_xy, float)[:2] - eye[:2])
    surf = eye[2] + s_b * (z_star - eye[2])
    line = eye[2] + s_b * (drone_z - eye[2])
    uv, depth = project(cam, np.array([[bxy[0], bxy[1], surf], [bxy[0], bxy[1], line]]))
    px = float(abs(uv[0, 1] - uv[1, 1])) if (depth > 0).all() else 0.0
    return float(line - surf), px


def legible(gap_m: float, gap_px: float, cfg: dict) -> bool:
    """The answer-deciding gap is big enough to see (no rule configured = always legible)."""
    lg = cfg.get("legible")
    return lg is None or (abs(gap_m) >= lg["gap_m"] and gap_px >= lg["gap_px"])


def prepare_masks(p: Patch, cfg: dict) -> dict:
    return dict(bare=bare_ground(p, cfg["bare_ground_max_m"]),
                obstacle_dist=obstacle_distance(p, cfg["obstacle_min_m"]))


def _target_ok(p, masks, cfg, x, y) -> bool:
    h, w = p.dsm.shape
    ix, iy = int(np.floor(x / p.cell)), int(np.floor(y / p.cell))
    if not (2 <= ix < w - 3 and 2 <= iy < h - 3):
        return False
    win = (slice(iy, iy + 2), slice(ix, ix + 2))          # the four vertices of the cell holding the target
    return bool(masks["bare"][win].all() and (masks["obstacle_dist"][win] >= cfg["target_obstacle_dist_m"]).all())


def sample_scene(p: Patch, masks: dict, rng: np.random.Generator, cfg: dict, rc: dict,
                 theta_bin: tuple[float, float]) -> dict | None:
    """One scene with 4 targets, a drone and a camera whose theta lies in `theta_bin`, or None."""
    h, w = p.dsm.shape
    ext = np.array([w, h]) * p.cell
    center = ext / 2 + rng.uniform(-1, 1, 2) * rc.get("center_jitter_m", 300)
    edge = 10 * p.cell

    def inside(xy):
        return edge <= xy[0] <= ext[0] - edge and edge <= xy[1] <= ext[1] - edge

    # candidate target spots; 4 are chosen below once the drone and camera are known
    cands = []
    for _ in range(600):
        r, a = rng.uniform(*rc["target_radius_m"]), rng.uniform(0, 2 * np.pi)
        xy = center + r * np.array([np.sin(a), np.cos(a)])
        if inside(xy) and _target_ok(p, masks, cfg, *xy):
            cands.append(xy)
            if len(cands) == rc.get("n_candidates", 48):
                break
    if len(cands) < 8:
        return None
    cc = np.mean(cands, axis=0)

    az_d = rng.uniform(0, 360)
    dist = rng.uniform(*rc["drone_dist_m"])
    dxy = cc + dist * np.array([np.sin(np.radians(az_d)), np.cos(np.radians(az_d))])
    if not inside(dxy):
        return None
    agl = float(rng.uniform(*rc["agl_m"]))
    dz0 = float(height_at(p.dtm, p.cell, *dxy))
    ix, iy = int(dxy[0] / p.cell), int(dxy[1] / p.cell)
    r5 = max(1, int(5 / p.cell))
    if p.dsm[max(0, iy - r5):iy + r5 + 1, max(0, ix - r5):ix + r5 + 1].max() > dz0 + agl - cfg["drone_clear_dsm_m"]:
        return None

    eye = cfg["target_eye_m"]
    cg = [np.array([x, y, float(height_at(p.dtm, p.cell, x, y))]) for x, y in cands]
    dg = np.array([*dxy, dz0])
    dtop = dg + [0, 0, agl]
    # frame all candidates and the drone column up to the highest altitude any twin / ladder item may use
    pts = np.array(cg + [dg, dtop, dg + [0, 0, max(agl, rc.get("agl_range", [0, 130])[1])]])
    theta_req = rng.uniform(*theta_bin)
    az_c = (az_d + rng.choice([-1, 1]) * theta_req) % 360
    pitch = float(rng.uniform(*cfg["pitch_deg"]))
    im = cfg["image"]
    cam = fit_camera(pts.mean(0), az_c, pitch, pts, hfov=im["hfov_deg"], w=im["width"], h=im["height"],
                     margin_px=im["margin_px"])

    # choose 4 well-separated targets covering as many (drone sees?, camera sees?) combinations as possible,
    # using only targets whose answer the picture shows plainly (legible) when a legibility rule is set
    combo = [(is_visible(p.dsm, p.cell, g + [0, 0, eye], dtop)[0], is_visible(p.dsm, p.cell, cam.pos, g + [0, 0, eye])[0])
             for g in cg]
    leg = [True] * len(cg)
    if rc.get("legible"):
        lcfg = dict(legible=rc["legible"])
        mmin = rc.get("margins", cfg["margins"])["min"]
        for i, g in enumerate(cg):
            z_star, s_b = critical_height(p.dsm, p.cell, g + [0, 0, eye], dxy)
            gm, gp = evidence(cam, g + [0, 0, eye], dxy, dtop[2], z_star, s_b)
            leg[i] = legible(gm, gp, lcfg) and abs(dtop[2] - z_star) >= mmin
    order = list(rng.permutation(len(cg)))
    chosen = []

    def far_enough(i):
        return all(np.hypot(*(cg[i][:2] - cg[j][:2])) >= rc["target_sep_m"] for j in chosen)

    for key in ((True, False), (False, False), (False, True), (True, True)):      # rarest first
        i = next((i for i in order if i not in chosen and leg[i] and combo[i] == key and far_enough(i)), None)
        if i is not None:
            chosen.append(i)
    for want_leg in (True, False):
        for i in order:
            if len(chosen) == 4:
                break
            if i not in chosen and leg[i] == want_leg and far_enough(i):
                chosen.append(i)
    if len(chosen) < 4 or sum(leg[i] for i in chosen) < rc.get("min_legible_targets", 0):
        return None
    if sum(leg[i] and not combo[i][0] for i in chosen) < rc.get("min_legible_no", 0):   # a plainly blocked target
        return None
    tg = [cg[i] for i in rng.permutation(chosen)]
    tc = np.mean([t[:2] for t in tg], axis=0)
    theta = angle_diff(compass_az(tc, cam.pos), compass_az(tc, dxy))
    if not theta_bin[0] <= theta <= theta_bin[1]:
        return None
    return dict(
        patch=p.name, cell=p.cell,
        targets=[dict(label=LABELS[i], xy=[float(v) for v in t[:2]], ground=[float(v) for v in t],
                      eye=[float(t[0]), float(t[1]), float(t[2] + eye)]) for i, t in enumerate(tg)],
        drone=dict(xy=[float(v) for v in dxy], ground=[float(v) for v in dg], agl=agl,
                   xyz=[float(v) for v in dtop], az=float(az_d), dist=float(dist)),
        camera=dict(cam=cam.to_dict(), az=float(compass_az(tc, cam.pos)), pitch=pitch),
        theta=theta,
    )


def blocker_type(p: Patch, xy) -> str:
    ix, iy = int(round(xy[0] / p.cell)), int(round(xy[1] / p.cell))
    iy, ix = min(max(iy, 0), p.dsm.shape[0] - 1), min(max(ix, 0), p.dsm.shape[1] - 1)
    if p.cover is not None:
        return "building" if p.cover[iy, ix] == 2 else "terrain"
    if p.dsm[iy, ix] - p.dtm[iy, ix] < 2.0:
        return "terrain"
    win = p.dsm[max(0, iy - 2):iy + 3, max(0, ix - 2):ix + 3]
    return "building" if win.std() < 0.6 else "trees"


def target_los(p: Patch, caster, renderer, tgt_eye, drone_xyz) -> dict:
    """All three solvers for one target/drone pair, plus the critical altitude and the deciding point."""
    t, d = np.asarray(tgt_eye, float), np.asarray(drone_xyz, float)
    vis_a, clr = is_visible(p.dsm, p.cell, t, d)
    z_star, s_b = critical_height(p.dsm, p.cell, t, d[:2])
    vis_b = bool(caster.visible(t[None], d[None])[0])
    vis_c = bool(renderer.drone_sees(d, t))
    bxy = t[:2] + s_b * (d[:2] - t[:2]) if np.isfinite(s_b) else t[:2]
    return dict(vis=bool(vis_a), clearance=float(clr), z_star=float(z_star), block_frac=float(s_b),
                block_xy=[float(v) for v in bxy], block_dist=float(np.hypot(*(bxy - t[:2]))),
                agree=dict(a=bool(vis_a), b=vis_b, c=vis_c))


def label_scene(s: dict, p: Patch, caster, renderer, cfg: dict) -> dict:
    """Add per-target labels and a scene-level `valid` / `drop_reason`; keeps the camera render in `_render`."""
    from sightline.render import Cam

    d = np.array(s["drone"]["xyz"])
    dz0 = s["drone"]["ground"][2]
    cam = Cam(**s["camera"]["cam"])
    for t in s["targets"]:
        r = target_los(p, caster, renderer, t["eye"], d)
        gm, gp = evidence(cam, t["eye"], d[:2], d[2], r["z_star"], r["block_frac"])
        t.update(drone_vis=r["vis"], clearance=r["clearance"], h_star=r["z_star"] - dz0,
                 margin=s["drone"]["agl"] - (r["z_star"] - dz0), block_frac=r["block_frac"],
                 block_xy=r["block_xy"], block_dist=r["block_dist"],
                 block_type=blocker_type(p, r["block_xy"]), agree=r["agree"],
                 cam_vis=bool(is_visible(p.dsm, p.cell, cam.pos, t["eye"])[0]), gap_m=gm, gap_px=gp)
        t["ok"] = bool(len(set(r["agree"].values())) == 1 and abs(t["margin"]) >= cfg["margins"]["min"]
                       and (t["drone_vis"] or t["block_dist"] >= cfg.get("block_min_dist_m",
                                                                          cfg["target_obstacle_dist_m"]))
                       and legible(gm, gp, cfg))
    rgb, depth = renderer.render(cam, haze=True)
    s["_render"] = (rgb, depth)
    s["valid"], s["drop_reason"] = True, None
    if (depth[int(0.4 * depth.shape[0]):] == 0).any():
        s["valid"], s["drop_reason"] = False, "sky_in_view"
    elif not is_visible(p.dsm, p.cell, cam.pos, d)[0]:
        s["valid"], s["drop_reason"] = False, "drone_hidden"
    return s
