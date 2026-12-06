"""Build the SightLine Fire-SAR benchmark dataset: fetch/load forest aerial tiles -> composite realistic early
forest fires & wildfire distractors -> enforce legibility & balance -> emit S1/S2/S3 items and QC overlays.

python -m sightline.sar_build --config configs/sar.yaml --out data/sar --n-scenes 60 --seed 42
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from sightline.sar_fetch import prepare_sar_tiles
from sightline.sar_synth import (
    DISTRACTORS,
    FIRE_STAGES,
    apply_lighting,
    composite_distractor,
    composite_fire,
    draw_coord_grid,
    draw_verify_overlay,
)

PROMPTS = {
    "S1": (
        "This is a top-down aerial drone image of wooded terrain with a 0-100 coordinate grid "
        "(X from 0 left to 100 right; Y from 0 top to 100 bottom). "
        "Are any forest fires (active flames or smoldering burn spots with smoke) visible anywhere in the terrain? "
        "Ignore low mist/cloud wisps, orange autumn foliage, and dark shadows. "
        "Finish with a final line 'Answer: yes' or 'Answer: no'."
    ),
    "S2": (
        "This is a top-down aerial drone image of wooded terrain with a 0-100 coordinate grid "
        "(X from 0 left to 100 right; Y from 0 top to 100 bottom). "
        "Locate every forest fire (active flame or smoldering burn core with smoke) and give the (x, y) coordinate "
        "of each fire's ignition core (where the charred spot / smoke originates, not the downwind smoke tip) on the "
        "0-100 scale, or none if no fire is present. Ignore mist/clouds, autumn foliage, and dark shadows. "
        "Finish with a final line like 'Answer: (34, 72), (81, 19)' or 'Answer: none'."
    ),
    "S3": (
        "This is a top-down aerial drone image of wooded terrain with a 0-100 coordinate grid "
        "(X from 0 left to 100 right; Y from 0 top to 100 bottom). "
        "How many distinct forest fires (active or smoldering burn spots with smoke) are visible in the terrain? "
        "Ignore mist/clouds, autumn foliage, and dark shadows. "
        "Finish with a final line like 'Answer: 2' or 'Answer: 0'."
    ),
}


def _place_candidates(
    existing: list[tuple[float, float]],
    margin_u: float,
    sep_u: float,
    rng: np.random.Generator,
    max_tries: int = 80,
) -> tuple[float, float] | None:
    for _ in range(max_tries):
        x = float(rng.uniform(margin_u, 100.0 - margin_u))
        y = float(rng.uniform(margin_u, 100.0 - margin_u))
        if all(np.hypot(x - ex, y - ey) >= sep_u for ex, ey in existing):
            return round(x, 1), round(y, 1)
    return None


def build_sar_scene(
    scene_id: str,
    tile_meta: dict,
    base_rgb: np.ndarray,
    cfg: dict,
    n_fires: int,
    n_distractors: int,
    fire_stage: str,
    occlusion: str,
    lighting: str,
    rng: np.random.Generator,
    drops: Counter,
    fixed_distractors: list[dict] | None = None,
    twin_group: str | None = None,
    twin_role: str | None = None,
) -> tuple[dict, Image.Image, Image.Image] | None:
    """Composite wildfire distractors + n_fires onto base_rgb, draw grid + verify image."""
    image_size = int(cfg["image_size"])
    border_px = int(cfg["border_px"])
    map_px = image_size - 2 * border_px
    leg = cfg["legibility"]
    margin_u = float(leg["min_edge_margin_u"])
    sep_u = float(leg["min_sep_u"])
    min_px = int(leg["min_core_px"])
    min_contrast = float(leg["min_contrast"])
    px_lo, px_hi = cfg["altitudes"][tile_meta["altitude_tier"]]["core_px"]

    if base_rgb.shape[:2] != (map_px, map_px):
        base_rgb = np.asarray(Image.fromarray(base_rgb).resize((map_px, map_px), Image.Resampling.LANCZOS))
    canvas = base_rgb.copy()
    wind_deg = float(rng.uniform(0.0, 360.0))

    placed_xy: list[tuple[float, float]] = []
    distractors: list[dict] = []

    if fixed_distractors is not None:
        for dis in fixed_distractors:
            cx_px = (dis["x"] / 100.0) * map_px
            cy_px = (dis["y"] / 100.0) * map_px
            composite_distractor(
                canvas,
                cx_px,
                cy_px,
                dis["size_px"],
                dis["kind"],
                wind_deg,
                np.random.default_rng(dis["sprite_seed"]),
            )
            placed_xy.append((dis["x"], dis["y"]))
            distractors.append(dict(dis))
    else:
        for _ in range(n_distractors):
            pt = _place_candidates(placed_xy, margin_u, sep_u, rng)
            if pt is None:
                continue
            kind = str(DISTRACTORS[int(rng.integers(len(DISTRACTORS)))])
            sz = int(rng.integers(max(min_px, px_lo), px_hi + 3))
            s_seed = int(rng.integers(0, 2**31 - 1))
            cx_px = (pt[0] / 100.0) * map_px
            cy_px = (pt[1] / 100.0) * map_px
            composite_distractor(canvas, cx_px, cy_px, sz, kind, wind_deg, np.random.default_rng(s_seed))
            placed_xy.append(pt)
            distractors.append(dict(x=pt[0], y=pt[1], kind=kind, size_px=sz, sprite_seed=s_seed))

    fires: list[dict] = []
    for _ in range(n_fires):
        placed_ok = False
        for _attempt in range(25):
            pt = _place_candidates(placed_xy, margin_u, sep_u, rng)
            if pt is None:
                drops["no_space"] += 1
                return None
            sz = int(rng.integers(max(min_px, px_lo), px_hi + 1))
            cx_px = (pt[0] / 100.0) * map_px
            cy_px = (pt[1] / 100.0) * map_px
            trial = canvas.copy()
            contrast = composite_fire(
                trial,
                cx_px,
                cy_px,
                core_px=sz,
                stage=fire_stage,
                wind_deg=wind_deg,
                occlude_partial=(occlusion == "partial"),
                rng=rng,
            )
            if contrast >= min_contrast:
                canvas = trial
                placed_xy.append(pt)
                fires.append(
                    dict(
                        x=pt[0],
                        y=pt[1],
                        size_px=sz,
                        stage=fire_stage,
                        wind_deg=round(wind_deg, 1),
                        contrast=round(contrast, 1),
                        occluded=(occlusion == "partial"),
                    )
                )
                placed_ok = True
                break
        if not placed_ok:
            drops["low_contrast"] += 1
            return None

    canvas = apply_lighting(canvas, lighting)
    grid_img = draw_coord_grid(canvas, image_size=image_size, border_px=border_px)
    verify_img = draw_verify_overlay(
        grid_img,
        fires,
        distractors,
        tol_u=float(cfg["tolerances"]["strict"]),
        image_size=image_size,
        border_px=border_px,
    )
    scene = dict(
        scene_id=scene_id,
        tile_id=tile_meta["tile_id"],
        site=tile_meta["site"],
        source=tile_meta.get("source", "pdok"),
        image=f"images/{scene_id}.jpg",
        verify_image=f"images_verify/{scene_id}_gt.jpg",
        twin_group=twin_group,
        twin_role=twin_role,
        fires=fires,
        distractors=distractors,
        knobs=dict(
            altitude_tier=tile_meta["altitude_tier"],
            span_m=tile_meta["span_m"],
            clutter_tier=tile_meta["clutter_tier"],
            clutter_score=tile_meta["clutter_score"],
            fire_stage=fire_stage if n_fires > 0 else "none",
            occlusion=occlusion,
            lighting=lighting,
            n_fires=n_fires,
            n_distractors=len(distractors),
        ),
    )
    return scene, grid_img, verify_img


def _make_scene_items(scene: dict) -> list[dict]:
    sid = scene["scene_id"]
    pts = [[f["x"], f["y"]] for f in scene["fires"]]
    n_f = len(pts)
    base_meta = dict(
        scene_id=sid,
        image=scene["image"],
        verify_image=scene["verify_image"],
        twin_group=scene["twin_group"],
        twin_role=scene["twin_role"],
        distractors=[[d["x"], d["y"]] for d in scene["distractors"]],
        knobs=scene["knobs"],
    )
    return [
        dict(id=f"{sid}-S1", qtype="S1", question=PROMPTS["S1"], answer="yes" if n_f > 0 else "no", **base_meta),
        dict(id=f"{sid}-S2", qtype="S2", question=PROMPTS["S2"], answer=pts, **base_meta),
        dict(id=f"{sid}-S3", qtype="S3", question=PROMPTS["S3"], answer=n_f, **base_meta),
    ]


def build_sar_dataset(
    cfg: dict,
    out_dir: Path,
    n_scenes: int = 60,
    local_dir: Path | None = None,
    seed: int = 42,
) -> dict:
    """End-to-end Forest Fire dataset builder: tiles -> balanced + twin scenes -> images + items + build_log."""
    out_dir = Path(out_dir)
    img_dir = out_dir / "images"
    ver_dir = out_dir / "images_verify"
    img_dir.mkdir(parents=True, exist_ok=True)
    ver_dir.mkdir(parents=True, exist_ok=True)

    n_tiles = min(max(6, n_scenes), 18)
    tiles = prepare_sar_tiles(cfg, out_dir / "tiles", local_dir=local_dir, n_tiles=n_tiles, seed=seed)
    rng = np.random.default_rng(seed)

    scenes: list[dict] = []
    items: list[dict] = []
    drops: Counter = Counter()

    n_twin_pairs = max(1, (n_scenes // 8)) if n_scenes >= 4 else 0
    n_single = n_scenes - 2 * n_twin_pairs

    def save_scene(res):
        scene, grid_img, verify_img = res
        grid_img.save(out_dir / scene["image"], quality=92)
        verify_img.save(out_dir / scene["verify_image"], quality=90)
        scenes.append(scene)
        items.extend(_make_scene_items(scene))

    idx = 0
    for pair_i in range(n_twin_pairs):
        tmeta = tiles[pair_i % len(tiles)]
        base_rgb = np.asarray(Image.open(tmeta["path"]).convert("RGB"))
        occ = "partial" if pair_i % 2 == 1 else "none"
        light = "dusk_haze" if (pair_i // 2) % 2 == 1 else "clear"
        stage = str(FIRE_STAGES[pair_i % len(FIRE_STAGES)])
        n_dis = int(rng.integers(2, 5))
        tg = f"twin_{pair_i:03d}"

        res0 = None
        for _ in range(10):
            res0 = build_sar_scene(
                f"sar_{idx:04d}",
                tmeta,
                base_rgb,
                cfg,
                n_fires=0,
                n_distractors=n_dis,
                fire_stage="none",
                occlusion="none",
                lighting=light,
                rng=rng,
                drops=drops,
                twin_group=tg,
                twin_role="empty",
            )
            if res0 is not None:
                break
        if res0 is None:
            continue
        save_scene(res0)
        idx += 1

        res1 = None
        for _ in range(15):
            res1 = build_sar_scene(
                f"sar_{idx:04d}",
                tmeta,
                base_rgb,
                cfg,
                n_fires=1,
                n_distractors=n_dis,
                fire_stage=stage,
                occlusion=occ,
                lighting=light,
                rng=rng,
                drops=drops,
                fixed_distractors=res0[0]["distractors"],
                twin_group=tg,
                twin_role="occupied",
            )
            if res1 is not None:
                break
        if res1 is not None:
            save_scene(res1)
            idx += 1

    counts_cycle = [0, 1, 0, 2, 0, 3, 0, 1, 0, 2]   # half the single scenes have no fire (S1 balanced ~50/50)
    n_fire_scenes = 0
    for s_i in range(n_single):
        tmeta = tiles[(n_twin_pairs + s_i) % len(tiles)]
        base_rgb = np.asarray(Image.open(tmeta["path"]).convert("RGB"))
        n_f = counts_cycle[s_i % len(counts_cycle)]
        occ = "partial" if (n_f > 0 and s_i % 3 == 1) else "none"
        light = "dusk_haze" if s_i % 5 == 2 else "clear"
        stage = str(FIRE_STAGES[n_fire_scenes % len(FIRE_STAGES)]) if n_f > 0 else "none"
        n_fire_scenes += int(n_f > 0)
        n_dis = int(rng.integers(2, 5))

        for _ in range(15):
            res = build_sar_scene(
                f"sar_{idx:04d}",
                tmeta,
                base_rgb,
                cfg,
                n_fires=n_f,
                n_distractors=n_dis,
                fire_stage=stage,
                occlusion=occ,
                lighting=light,
                rng=rng,
                drops=drops,
            )
            if res is not None:
                save_scene(res)
                idx += 1
                break

    (out_dir / "scenes.jsonl").write_text("".join(json.dumps(s) + "\n" for s in scenes))
    (out_dir / "items.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))

    log = dict(
        version=cfg["version"],
        seed=seed,
        n_tiles=len(tiles),
        n_scenes=len(scenes),
        n_items=len(items),
        drops=dict(drops),
        by_altitude=dict(Counter(s["knobs"]["altitude_tier"] for s in scenes)),
        by_clutter=dict(Counter(s["knobs"]["clutter_tier"] for s in scenes)),
        by_fire_stage=dict(Counter(s["knobs"]["fire_stage"] for s in scenes)),
        by_occlusion=dict(Counter(s["knobs"]["occlusion"] for s in scenes)),
        by_lighting=dict(Counter(s["knobs"]["lighting"] for s in scenes)),
        by_n_fires=dict(Counter(str(s["knobs"]["n_fires"]) for s in scenes)),
    )
    (out_dir / "build_log.json").write_text(json.dumps(log, indent=2))
    return log


def main():
    ap = argparse.ArgumentParser(description="Build SightLine Forest-Fire SAR dataset.")
    ap.add_argument("--config", default="configs/sar.yaml")
    ap.add_argument("--out", default="data/sar")
    ap.add_argument("--n-scenes", type=int, default=60)
    ap.add_argument("--local-dir", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    log = build_sar_dataset(
        cfg,
        Path(args.out),
        n_scenes=args.n_scenes,
        local_dir=Path(args.local_dir) if args.local_dir else None,
        seed=args.seed,
    )
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
