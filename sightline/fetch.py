"""Downloads: AHN tiles, PDOK aerial photos, Copernicus GLO-30, Sentinel-2 true colour."""
from __future__ import annotations

import io
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import requests
from PIL import Image
from rasterio.transform import from_origin

AHN_URL = "https://service.pdok.nl/rws/ahn/atom/downloads/{kind}_05m/{prefix}_{tile}.tif"
PDOK_WMS = "https://service.pdok.nl/hwh/luchtfotorgb/wms/v1_0"
COP30_URL = ("https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM/"
             "Copernicus_DSM_COG_10_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM.tif")
EARTH_SEARCH = "https://earth-search.aws.element84.com/v1/search"


def fetch_ahn_tiles(tile_ids: list[str], out_dir: Path) -> list[Path]:
    """Download DSM (R_) and DTM (M_) 0.5 m tiles; skips files already present."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(kind, prefix, t) for t in tile_ids for kind, prefix in (("dsm", "R"), ("dtm", "M"))]

    def get(job):
        kind, prefix, t = job
        out = out_dir / f"{prefix}_{t}.tif"
        if not out.exists() or out.stat().st_size == 0:
            subprocess.run(["curl", "-s", "-f", "--retry", "3", "-o", str(out),
                            AHN_URL.format(kind=kind, prefix=prefix, tile=t)], check=True)
        return out

    with ThreadPoolExecutor(10) as ex:
        return list(ex.map(get, jobs))


def fetch_ortho_pdok(bbox: tuple[float, float, float, float], res_m: float, layer: str, out: Path,
                     chunk_m: float = 1000.0) -> Path:
    """Aerial photo for an RD-New bbox (minx, miny, maxx, maxy) as an RGB GeoTIFF, fetched in WMS chunks."""
    minx, miny, maxx, maxy = bbox
    px = int(round(chunk_m / res_m))
    nx, ny = int(np.ceil((maxx - minx) / chunk_m)), int(np.ceil((maxy - miny) / chunk_m))
    full = np.zeros((ny * px, nx * px, 3), np.uint8)

    def get(ij):
        i, j = ij      # i = column (east), j = row from the north
        x0, y1 = minx + i * chunk_m, maxy - j * chunk_m
        params = dict(SERVICE="WMS", VERSION="1.3.0", REQUEST="GetMap", LAYERS=layer, STYLES="",
                      CRS="EPSG:28992", BBOX=f"{x0},{y1 - chunk_m},{x0 + chunk_m},{y1}",
                      WIDTH=px, HEIGHT=px, FORMAT="image/jpeg")
        for _ in range(4):
            r = requests.get(PDOK_WMS, params=params, timeout=120)
            if r.ok and r.headers.get("content-type", "").startswith("image"):
                return ij, np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
        raise RuntimeError(f"WMS failed for chunk {ij}: {r.status_code} {r.text[:200]}")

    with ThreadPoolExecutor(6) as ex:
        for (i, j), img in ex.map(get, [(i, j) for i in range(nx) for j in range(ny)]):
            full[j * px:(j + 1) * px, i * px:(i + 1) * px] = img
    h, w = int(round((maxy - miny) / res_m)), int(round((maxx - minx) / res_m))
    full = full[:h, :w]
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out, "w", driver="GTiff", height=h, width=w, count=3, dtype="uint8", crs="EPSG:28992",
                       transform=from_origin(minx, maxy, res_m, res_m), compress="jpeg") as ds:
        ds.write(full.transpose(2, 0, 1))
    return out


def fetch_copernicus(lat: int, lon: int, out_dir: Path) -> Path:
    """Copernicus GLO-30 DSM tile whose south-west corner is (lat, lon)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    url = COP30_URL.format(ns="N" if lat >= 0 else "S", lat=abs(lat), ew="E" if lon >= 0 else "W", lon=abs(lon))
    out = out_dir / url.rsplit("/", 1)[1]
    if not out.exists():
        subprocess.run(["curl", "-s", "-f", "--retry", "3", "-o", str(out), url], check=True)
    return out


def find_sentinel2(bbox_lonlat, date_range: str, max_cloud: float = 5.0) -> list[dict]:
    """Sentinel-2 L2A items intersecting the bbox, least cloudy first (Earth Search STAC, collection 1).
    date_range like 2024-10-01T00:00:00Z/2024-12-15T00:00:00Z."""
    body = {"collections": ["sentinel-2-c1-l2a"], "bbox": list(bbox_lonlat), "datetime": date_range,
            "query": {"eo:cloud_cover": {"lt": max_cloud}}, "limit": 100}
    feats = requests.post(EARTH_SEARCH, json=body, timeout=60).json().get("features", [])
    if not feats:
        raise RuntimeError("no Sentinel-2 scene found")
    return sorted(feats, key=lambda f: f["properties"]["eo:cloud_cover"])


BAG_WFS = "https://service.pdok.nl/lv/bag/wfs/v2_0"


def fetch_bag_buildings(bbox_rd: tuple[float, float, float, float], out: Path) -> list[dict]:
    """BAG building footprints (GeoJSON geometries, RD New) intersecting the bbox; cached in `out`."""
    import json
    if out.exists():
        return json.loads(out.read_text())
    geoms, start = [], 0
    while True:
        params = dict(service="WFS", version="2.0.0", request="GetFeature", typeNames="bag:pand", count=1000,
                      startIndex=start, outputFormat="application/json",
                      bbox=",".join(str(v) for v in bbox_rd) + ",urn:ogc:def:crs:EPSG::28992")
        feats = requests.get(BAG_WFS, params=params, timeout=120).json()["features"]
        geoms += [f["geometry"] for f in feats if f.get("geometry")]
        if len(feats) < 1000:
            break
        start += 1000
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(geoms))
    return geoms
