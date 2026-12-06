"""Fetch real 8 cm/px PDOK rural aerial tiles or load local top-down landscape images for SightLine SAR.

python -m sightline.sar_fetch --config configs/sar.yaml --out data/sar/tiles [--local-dir DIR] [--n-tiles 18]
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import requests
import yaml
from PIL import Image
from scipy import ndimage

LOCAL_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def clutter_score(rgb: np.ndarray) -> float:
    """Mean gradient magnitude on luminance as a measure of background visual clutter."""
    arr = np.asarray(rgb, dtype=np.float32)
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    gx = ndimage.sobel(lum, axis=1)
    gy = ndimage.sobel(lum, axis=0)
    return float(np.hypot(gx, gy).mean())


def fetch_pdok_tile(
    wms_url: str,
    layer: str,
    crs: str,
    cx: float,
    cy: float,
    span_m: float,
    out_px: int,
    out_path: Path,
) -> Path:
    """Fetch a single square RGB tile via PDOK WMS 1.3.0 GetMap and cache on disk."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 0:
        arr = np.asarray(Image.open(out_path).convert("RGB"))
        if arr.shape[:2] == (out_px, out_px) and float(arr.std()) >= 5.0:
            return out_path

    half = span_m / 2.0
    params = {
        "SERVICE": "WMS",
        "VERSION": "1.3.0",
        "REQUEST": "GetMap",
        "LAYERS": layer,
        "STYLES": "",
        "CRS": crs,
        "BBOX": f"{cx - half},{cy - half},{cx + half},{cy + half}",
        "WIDTH": out_px,
        "HEIGHT": out_px,
        "FORMAT": "image/jpeg",
    }
    last_err = None
    for _ in range(4):
        try:
            r = requests.get(wms_url, params=params, timeout=60)
            if r.ok and r.headers.get("content-type", "").startswith("image"):
                img = Image.open(io.BytesIO(r.content)).convert("RGB")
                if img.size != (out_px, out_px):
                    img = img.resize((out_px, out_px), Image.Resampling.LANCZOS)
                arr = np.asarray(img)
                if float(arr.std()) < 5.0:
                    raise RuntimeError(f"Blank PDOK tile (std={arr.std():.2f}) at ({cx}, {cy})")
                img.save(out_path, quality=94)
                return out_path
            last_err = f"HTTP {r.status_code}: {r.text[:200]}"
        except Exception as exc:  # noqa: BLE001
            last_err = repr(exc)
    raise RuntimeError(f"PDOK WMS failed for ({cx}, {cy}) span={span_m}: {last_err}")


def load_local_tiles(local_dir: Path, out_px: int) -> list[tuple[str, Image.Image]]:
    """Load, center-crop square, and resize all images from a local directory."""
    paths = sorted(p for p in Path(local_dir).iterdir() if p.is_file() and p.suffix.lower() in LOCAL_EXTS)
    out = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        w, h = img.size
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        img = img.crop((left, top, left + side, top + side))
        if img.size != (out_px, out_px):
            img = img.resize((out_px, out_px), Image.Resampling.LANCZOS)
        out.append((p.stem, img))
    return out


def prepare_sar_tiles(
    cfg: dict,
    cache_dir: Path,
    local_dir: Path | None = None,
    n_tiles: int = 18,
    seed: int = 0,
) -> list[dict]:
    """Fetch PDOK tiles (or load local tiles), score clutter, and split clutter_tier at the median."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    map_px = int(cfg["image_size"]) - 2 * int(cfg["border_px"])
    alt_items = list(cfg["altitudes"].items())
    rng = np.random.default_rng(seed)
    tiles: list[dict] = []

    if local_dir is not None:
        loaded = load_local_tiles(Path(local_dir), map_px)
        if not loaded:
            raise ValueError(f"No images found in {local_dir}")
        for idx in range(max(n_tiles, len(loaded)) if n_tiles > 0 else len(loaded)):
            if idx >= n_tiles:
                break
            stem, img = loaded[idx % len(loaded)]
            alt_tier, alt_cfg = alt_items[idx % len(alt_items)]
            tid = f"local_{stem}_{alt_tier}_{idx:02d}"
            out_path = cache_dir / f"{tid}.jpg"
            img.save(out_path, quality=94)
            arr = np.asarray(img)
            tiles.append(
                dict(
                    tile_id=tid,
                    site=stem,
                    source="local",
                    path=str(out_path),
                    altitude_tier=alt_tier,
                    span_m=float(alt_cfg["span_m"]),
                    clutter_score=round(clutter_score(arr), 2),
                )
            )
    else:
        pdok = cfg["pdok"]
        sites = list(pdok["sites"].items())
        for idx in range(n_tiles):
            site_name, (bx, by) = sites[idx % len(sites)]
            alt_tier, alt_cfg = alt_items[(idx // len(sites) + idx) % len(alt_items)]
            # Deterministic small jitter around each rural site center so tiles across rounds cover fresh ground
            round_idx = idx // len(sites)
            jx = float(rng.uniform(-160, 160)) if round_idx > 0 else 0.0
            jy = float(rng.uniform(-160, 160)) if round_idx > 0 else 0.0
            cx, cy = round(bx + jx, 1), round(by + jy, 1)
            tid = f"{site_name}_{alt_tier}_{idx:02d}"
            out_path = cache_dir / f"{tid}.jpg"
            fetch_pdok_tile(
                wms_url=pdok["wms_url"],
                layer=pdok["layer"],
                crs=pdok["crs"],
                cx=cx,
                cy=cy,
                span_m=float(alt_cfg["span_m"]),
                out_px=map_px,
                out_path=out_path,
            )
            arr = np.asarray(Image.open(out_path).convert("RGB"))
            tiles.append(
                dict(
                    tile_id=tid,
                    site=site_name,
                    source="pdok",
                    center_xy=[cx, cy],
                    path=str(out_path),
                    altitude_tier=alt_tier,
                    span_m=float(alt_cfg["span_m"]),
                    clutter_score=round(clutter_score(arr), 2),
                )
            )

    med = float(np.median([t["clutter_score"] for t in tiles])) if tiles else 0.0
    for t in tiles:
        t["clutter_tier"] = "high" if t["clutter_score"] >= med else "low"
    (cache_dir / "manifest.json").write_text(json.dumps(tiles, indent=2))
    return tiles


def main():
    ap = argparse.ArgumentParser(description="Fetch/prepare top-down landscape tiles for SightLine SAR.")
    ap.add_argument("--config", default="configs/sar.yaml")
    ap.add_argument("--out", default="data/sar/tiles")
    ap.add_argument("--local-dir", default=None)
    ap.add_argument("--n-tiles", type=int, default=18)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    tiles = prepare_sar_tiles(
        cfg,
        Path(args.out),
        local_dir=Path(args.local_dir) if args.local_dir else None,
        n_tiles=args.n_tiles,
        seed=args.seed,
    )
    print(f"Prepared {len(tiles)} tiles in {args.out}")


if __name__ == "__main__":
    main()
