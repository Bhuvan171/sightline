"""Build a SightLine split end to end: sample scenes -> label with 3 solvers -> items -> images -> balance -> write.

python -m sightline.build --config configs/v1.yaml --split nl_test --out data/v1 [--limit 200] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

SPLITS = {"train": ("nl", "train"), "nl_test": ("nl", "test"), "him_test": ("himalaya", "test"),
          "him_train": ("himalaya", "train")}


def item_cfg(cfg: dict, rc: dict) -> dict:
    """Global config + the region keys items need, in one flat dict."""
    out = dict(cfg, agl_range=rc["agl_range"])
    for key in ("ladder_heights", "twin_delta_m", "margins", "block_min_dist_m", "legible"):     # region overrides
        if key in rc:
            out[key] = rc[key]
    return out


def scene_markers(s: dict, agl: float) -> list[dict]:
    m = [dict(label=t["label"], kind="target", ground_xyz=np.array(t["ground"])) for t in s["targets"]]
    g = np.array(s["drone"]["ground"])
    m.append(dict(label="DRONE", kind="drone", ground_xyz=g, top_xyz=g + [0, 0, agl]))
    return m


def image_name(sid: str, spec: dict, ext: str) -> str:
    if spec["view"] == "topdown":
        return f"{sid}_topdown.{ext}"
    return f"{sid}_oblique_{spec['agl']:.0f}.{ext}"


def patch_worker(job: dict) -> dict:
    from sightline.items import make_items
    from sightline.raycast import MeshCaster
    from sightline.render import Cam, Renderer, draw_overlay, render_topdown
    from sightline.scene import label_scene, prepare_masks, sample_scene, target_los
    from sightline.terrain import load_patch
    from sightline.validate import check_legibility

    cfg, rc, split = job["cfg"], job["rc"], job["split"]
    icfg = item_cfg(cfg, rc)
    out_img = Path(job["out"]) / "images"
    out_img.mkdir(parents=True, exist_ok=True)
    train = split.endswith("train")
    ext = "jpg" if train else "png"
    variants = ("oblique", "topdown") if train else ("oblique", "topdown", "text")
    W, H = cfg["image"]["width"], cfg["image"]["height"]

    p = load_patch(job["patch_path"])
    masks = prepare_masks(p, cfg)
    caster = MeshCaster(p.dsm, p.cell)
    renderer = Renderer(p)
    rng = np.random.default_rng(job["seed"])
    bins = cfg["theta_bins"]
    items, scenes, drops = [], [], Counter()
    n_targets = n_disagree = tries = 0
    k = 0
    while k < job["n_scenes"] and tries < job["n_scenes"] * 150:     # sampler retries are cheap (no render)
        tries += 1
        s = sample_scene(p, masks, rng, cfg, rc, tuple(bins[k % len(bins)]))
        if s is None:
            drops["sample_failed"] += 1
            continue
        s = label_scene(s, p, caster, renderer, icfg)
        n_targets += len(s["targets"])
        n_disagree += sum(len(set(t["agree"].values())) > 1 for t in s["targets"])
        rgb, depth = s.pop("_render")
        if not s["valid"]:
            drops[s["drop_reason"]] += 1
            continue
        if not any(t["ok"] for t in s["targets"]):
            drops["no_ok_targets"] += 1
            continue
        sid = f"{split}-{p.name}-{job['shard']}{k:04d}"
        s["scene_id"], s["split"], s["region"] = sid, split, job["region"]
        cam = Cam(**s["camera"]["cam"])
        agl0 = s["drone"]["agl"]
        base_img, boxes = draw_overlay(rgb, depth, cam, scene_markers(s, agl0))
        if not check_legibility(boxes, W, H):
            drops["illegible"] += 1
            continue
        g = np.array(s["drone"]["ground"])

        def verify(t, agl):
            r = target_los(p, caster, renderer, t["eye"], g + [0, 0, agl])
            return r["vis"] if len(set(r["agree"].values())) == 1 else None

        its = make_items(s, p, icfg, rng, verify=verify, variants=variants, contour_m=rc["contour_m"],
                         text_step=rc["text_step_m"])
        images, bad = {}, set()
        for it in its:
            spec = it["image_spec"]
            it["image"] = None if spec is None else image_name(sid, spec, ext)
            if spec is not None and it["image"] not in images:
                name = it["image"]
                if spec["view"] == "topdown":
                    xy = np.array([t["xy"] for t in s["targets"]] + [s["drone"]["xy"]])
                    c = xy.mean(0)
                    half = float(np.max(np.abs(xy - c))) * 1.15 + 6 * rc["contour_m"] * p.cell
                    images[name] = render_topdown(p, scene_markers(s, agl0), c, half, size=W,
                                                  contour_m=rc["contour_m"], tex=renderer.tex)
                elif abs(spec["agl"] - agl0) < 0.05:
                    images[name] = base_img
                else:
                    im, bx = draw_overlay(rgb, depth, cam, scene_markers(s, spec["agl"]))
                    if not check_legibility(bx, W, H):
                        bad.add(name)
                    images[name] = im
        groups_bad = {it["probe_group"] for it in its if it["image"] in bad and it["probe_group"]}
        its = [it for it in its if it["image"] not in bad and (it["probe_group"] not in groups_bad)]
        drops["illegible_probe_image"] += len(bad)
        used = {it["image"] for it in its if it["image"]}
        for name in used:
            images[name].save(out_img / name, **({"quality": 92} if ext == "jpg" else {"compress_level": 1}))
        for it in its:
            it.update(split=split, region=job["region"])
        items.extend(its)
        scenes.append(s)
        k += 1
    renderer.r.delete()
    return dict(patch=p.name, items=items, scenes=scenes, drops=dict(drops), n_targets=n_targets,
                n_disagree=n_disagree, tries=tries)


def select(items: list[dict], cfg: dict, rng: np.random.Generator, strict: bool) -> tuple[list[dict], dict]:
    """Balanced main sets + all T2/T4 + probes (+ the base items probes pair with). Sets `main`."""
    from sightline.validate import balance_yes_no, cap_classes, select_balanced

    base_t1 = [it for it in items if it["qtype"] == "T1" and it["probe"] is None]
    obl = [it for it in base_t1 if it["variant"] == "oblique"]
    sel_obl, cells = select_balanced(obl, cfg["theta_bins"], rng, cfg.get("min_per_cell", 0), strict,
                                     by_tier=cfg.get("balance_by_tier", False), dist_split=True)
    main = sel_obl
    for v in ("topdown", "text"):
        main += balance_yes_no([it for it in base_t1 if it["variant"] == v], rng, by_dist=True)
    for q, v in (("T2", "oblique"), ("T2", "topdown"), ("T4", "oblique")):
        main += cap_classes([it for it in items if it["qtype"] == q and it["variant"] == v], rng)
    for it in items:
        it["main"] = False
    for it in main:
        it["main"] = True
    probes = [it for it in items if it["probe"] is not None]
    by_id = {it["id"]: it for it in items}
    partners = [by_id[it["probe_group"]] for it in probes if it["probe"] == "sym" and it["probe_group"] in by_id]
    keep = {it["id"]: it for it in main + probes + partners}
    return list(keep.values()), cells


def summarize(items: list[dict]) -> dict:
    c = Counter((it["qtype"], it["variant"], it["probe"] or "base", it["main"]) for it in items)
    ans = Counter((it["qtype"], it["variant"], it["answer"]) for it in items if it["main"])
    return dict(counts={"/".join(map(str, k)): v for k, v in sorted(c.items())},
                answers={"/".join(map(str, k)): v for k, v in sorted(ans.items())})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v1.yaml")
    ap.add_argument("--split", required=True, choices=list(SPLITS))
    ap.add_argument("--out", default="data/v1")
    ap.add_argument("--limit", type=int, default=None, help="number of scenes (default: config sizes)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    region, psplit = SPLITS[args.split]
    rc = cfg["regions"][region]
    index = json.load(open(Path("data/patches") / region / "index.json"))
    patches = [e for e in index if e["split"] == psplit and e["relief"] >= rc.get("min_relief_m", 0)]
    n_total = args.limit or cfg["sizes"][f"{args.split}_scenes"]
    shards = max(1, args.workers // len(patches))          # several workers per patch when patches are few
    per = math.ceil(n_total / (len(patches) * shards))
    out = Path(args.out) / args.split
    out.mkdir(parents=True, exist_ok=True)
    jobs = [dict(cfg=cfg, rc=rc, split=args.split, region=region, out=str(out), patch_path=e["path"], shard=k,
                 n_scenes=per, seed=args.seed * 100000 + i * 100 + k)
            for i, e in enumerate(patches) for k in range(shards)]
    t0 = time.time()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "4")             # workers share the CPU; avoid 64 threads each
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        results = []
        for r in pool.imap_unordered(patch_worker, jobs):
            results.append(r)
            print(f"[{time.time() - t0:6.0f}s] {r['patch']}: {len(r['scenes'])} scenes, {len(r['items'])} items, "
                  f"tries {r['tries']}, drops {r['drops']}", flush=True)
    items = [it for r in results for it in r["items"]]
    scenes = [s for r in results for s in r["scenes"]]
    rng = np.random.default_rng(args.seed)
    sel, cells = select(items, cfg, rng, args.strict)
    with open(out / "items.jsonl", "w") as f:
        for it in sorted(sel, key=lambda it: it["id"]):
            f.write(json.dumps(it) + "\n")
    with open(out / "scenes.jsonl", "w") as f:
        for s in scenes:
            f.write(json.dumps(s) + "\n")
    used = {it["image"] for it in sel if it.get("image")}
    removed = 0
    for img in (out / "images").iterdir():
        if img.name not in used:
            img.unlink()
            removed += 1
    drops = Counter()
    for r in results:
        drops.update(r["drops"])
    n_t = sum(r["n_targets"] for r in results)
    log = dict(split=args.split, scenes=len(scenes), tries=sum(r["tries"] for r in results), drops=dict(drops),
               solver_disagreement_rate=sum(r["n_disagree"] for r in results) / max(1, n_t), targets_labelled=n_t,
               items_generated=len(items), items_selected=len(sel), images_removed=removed,
               balanced_cells=cells, **summarize(sel), seconds=round(time.time() - t0))
    json.dump(log, open(out / "build_log.json", "w"), indent=1)
    print(json.dumps({k: log[k] for k in ("scenes", "drops", "solver_disagreement_rate", "items_selected",
                                         "balanced_cells")}, indent=1))


if __name__ == "__main__":
    main()
