"""Pick high-relief patch windows inside each AHN tile, fetch aerial photos, save patches.

python -m sightline.prepare --config configs/v1.yaml --region nl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
import yaml
from rasterio.enums import Resampling

from sightline.fetch import fetch_ortho_pdok
from sightline.terrain import make_patch, save_patch

ORTHO_LAYER = "2020_ortho25"   # AHN4 South Limburg was flown in 2020


def candidate_windows(dtm_path: Path, size_m: float, step_m: float = 250.0, max_nodata: float = 0.005,
                      coarse: int = 20) -> list[tuple[float, float, float]]:
    """(x0, y0, relief) for square windows fully inside the tile with almost no no-data; relief = p98 - p2."""
    with rasterio.open(dtm_path) as ds:
        a = ds.read(1, out_shape=(ds.height // coarse, ds.width // coarse), resampling=Resampling.nearest,
                    masked=True)
        b = ds.bounds
    res = (b.right - b.left) / a.shape[1]
    n = int(round(size_m / res))
    step = int(round(step_m / res))
    out = []
    for r in range(0, a.shape[0] - n + 1, step):
        for c in range(0, a.shape[1] - n + 1, step):
            w = a[r:r + n, c:c + n]
            if w.mask.mean() > max_nodata:
                continue
            v = w.compressed()
            x0 = b.left + c * res
            y0 = b.top - (r + n) * res
            out.append((x0, y0, float(np.percentile(v, 98) - np.percentile(v, 2))))
    return out


def pick_windows(cands, n: int, size_m: float, max_overlap: float = 0.3):
    """Greedy: highest relief first; windows may overlap by at most `max_overlap` of their side in each axis."""
    chosen = []
    for x0, y0, rel in sorted(cands, key=lambda c: -c[2]):
        if all(abs(x0 - cx) >= (1 - max_overlap) * size_m or abs(y0 - cy) >= (1 - max_overlap) * size_m
               for cx, cy, _ in chosen):
            chosen.append((x0, y0, rel))
        if len(chosen) == n:
            break
    return chosen


def _make_one(job) -> str:
    raw, t, name, x0, y0, size, cell, crs, path = job
    raw = Path(raw)
    ortho = Path("data/raw/ortho") / f"{name}.tif"
    if not ortho.exists():
        fetch_ortho_pdok((x0, y0, x0 + size, y0 + size), 0.5, ORTHO_LAYER, ortho)
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from sightline.fetch import fetch_bag_buildings
    geoms = fetch_bag_buildings((x0, y0, x0 + size, y0 + size), Path("data/raw/bag") / f"{name}.json")
    n = int(round(size / cell))
    mask = rasterize([(g, 1) for g in geoms], out_shape=(n, n), transform=from_origin(x0, y0 + size, cell, cell),
                     fill=0, dtype="uint8").astype(bool)[::-1] if geoms else np.zeros((n, n), bool)
    save_patch(make_patch([raw / f"R_{t}.tif"], [raw / f"M_{t}.tif"], ortho, x0, y0, size, cell, crs, name,
                          building_mask=np.ascontiguousarray(mask)), path)
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v1.yaml")
    ap.add_argument("--region", default="nl")
    ap.add_argument("--raw", default="data/raw/ahn")
    ap.add_argument("--out", default="data/patches")
    ap.add_argument("--per-tile", type=int, default=2)
    ap.add_argument("--force", action="store_true", help="rebuild patch files (cached aerial photos are reused)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))["regions"][args.region]
    raw, out = Path(args.raw), Path(args.out) / args.region
    out.mkdir(parents=True, exist_ok=True)
    if args.region == "himalaya":
        prepare_himalaya(cfg, out)
        return
    size = float(cfg["patch_m"])
    index, jobs = [], []
    for split, tiles in (("train", cfg["tiles_train"]), ("test", cfg["tiles_test"])):
        for t in tiles:
            wins = pick_windows(candidate_windows(raw / f"M_{t}.tif", size), args.per_tile, size)
            for k, (x0, y0, rel) in enumerate(wins):
                name = f"{t}_{k}"
                path = out / f"{name}.npz"
                if args.force or not path.exists():
                    jobs.append((str(raw), t, name, x0, y0, size, cfg["cell"], cfg["crs"], str(path)))
                index.append(dict(name=name, tile=t, split=split, x0=x0, y0=y0, relief=round(rel, 1),
                                  path=str(path)))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(args.workers) as ex:
        for name in ex.map(_make_one, jobs):
            print("built", name, flush=True)
    json.dump(index, open(out / "index.json", "w"), indent=1)



# ---------------------------------------------------------------- Himalaya (held-out region, test only)
HIMALAYA_PATCHES = {           # name: (lat, lon) of patch centre -> test: Chamoli district, Uttarakhand
    "chamoli_joshimath": (30.53, 79.58),
    "chamoli_rishiganga": (30.50, 79.72),
    "chamoli_pipalkoti": (30.43, 79.43),
}
HIMALAYA_TRAIN = {             # other Himalayan valleys in UTM 44N, all outside Chamoli district (training only)
    "uttarkashi_bhagirathi": (30.80, 78.60),
    "tehri_bhilangana": (30.45, 78.70),
    "kinnaur_sutlej": (31.55, 78.35),
    "pithoragarh_dharchula": (29.90, 80.50),
    "nepal_karnali": (29.30, 81.75),
}


def prepare_himalaya(cfg_region: dict, out: Path, raw: Path = Path("data/raw/himalaya")) -> list[dict]:
    """Copernicus GLO-30 (DSM; used as both surface and ground) + Sentinel-2 true colour, in UTM 44N."""
    from pyproj import Transformer
    from rasterio.warp import Resampling as WR, reproject
    from rasterio.transform import from_origin

    from sightline.fetch import fetch_copernicus, find_sentinel2
    from sightline.terrain import Patch, fill_nodata

    raw.mkdir(parents=True, exist_ok=True)
    cell, size = float(cfg_region["cell"]), float(cfg_region["patch_m"])
    n = int(round(size / cell))
    to_utm = Transformer.from_crs("EPSG:4326", cfg_region["crs"], always_xy=True)
    to_ll = Transformer.from_crs(cfg_region["crs"], "EPSG:4326", always_xy=True)
    dem_paths = {}
    index = []
    patches = [(n, ll, "test") for n, ll in HIMALAYA_PATCHES.items()] + \
              [(n, ll, "train") for n, ll in HIMALAYA_TRAIN.items()]
    for name, (lat, lon), split in patches:
        path = out / f"{name}.npz"
        cx, cy = to_utm.transform(lon, lat)
        x0, y0 = cx - size / 2, cy - size / 2
        if not path.exists():
            # DEM: reproject the needed Copernicus 1x1 degree tiles onto the patch grid (north-up), then flip.
            lon0, lat0 = to_ll.transform(x0, y0)
            lon1, lat1 = to_ll.transform(x0 + size, y0 + size)
            dst = np.full((n, n), np.nan, np.float32)
            dst_t = from_origin(x0, y0 + size, cell, cell)
            for la in range(int(np.floor(lat0)), int(np.floor(lat1)) + 1):
                for lo in range(int(np.floor(lon0)), int(np.floor(lon1)) + 1):
                    key = (la, lo)
                    if key not in dem_paths:
                        dem_paths[key] = fetch_copernicus(la, lo, raw)
                    tmp = np.full((n, n), np.nan, np.float32)
                    with rasterio.open(dem_paths[key]) as src:
                        reproject(rasterio.band(src, 1), tmp, dst_transform=dst_t, dst_crs=cfg_region["crs"],
                                  resampling=WR.bilinear, dst_nodata=np.nan)
                    dst = np.where(np.isnan(dst), tmp, dst)
            dem = np.ascontiguousarray(dst[::-1])
            dsm, dtm = fill_nodata(dem.copy(), dem.copy())
            # Texture: least-cloudy Sentinel-2 true-colour scene that fully covers the patch, at 10 m.
            ll = [min(lon0, lon1), min(lat0, lat1), max(lon0, lon1), max(lat0, lat1)]
            rgb = None
            for item in find_sentinel2(ll, "2023-10-01T00:00:00Z/2025-12-31T00:00:00Z", max_cloud=5):
                href = item["assets"]["visual"]["href"]
                with rasterio.open(href) as src:
                    if str(src.crs) != cfg_region["crs"]:
                        continue
                    win = rasterio.windows.from_bounds(x0, y0, x0 + size, y0 + size, src.transform)
                    a = src.read(window=win, out_shape=(3, int(size / 10), int(size / 10)), boundless=True, fill_value=0)
                if (a.sum(0) == 0).mean() < 0.005:
                    rgb = np.ascontiguousarray(a.transpose(1, 2, 0)[::-1])
                    print(name, "texture", item["id"], item["properties"]["eo:cloud_cover"], flush=True)
                    break
            if rgb is None:
                if split == "test":
                    raise RuntimeError(f"no full-cover Sentinel-2 scene for {name}")
                print("skip", name, "(no full-cover Sentinel-2 scene in this UTM zone)", flush=True)
                continue
            save_patch(Patch(dsm=dsm, dtm=dtm, rgb=rgb, cell=cell, origin=(x0 + cell / 2, y0 + cell / 2),
                             crs=cfg_region["crs"], name=name), path)
        z = np.load(path)["dtm"]
        rel = float(np.percentile(z, 98) - np.percentile(z, 2))
        index.append(dict(name=name, tile=name, split=split, x0=x0, y0=y0, relief=round(rel, 1), path=str(path)))
        print(split, name, f"relief {rel:.0f} m", flush=True)
    json.dump(index, open(out / "index.json", "w"), indent=1)
    return index


if __name__ == "__main__":
    main()
