"""Terrain patches in a local metre frame.

Conventions (used by every module):
- Arrays are indexed z[iy, ix]; local x = ix * cell (east), y = iy * cell (north); row 0 is SOUTH.
- The surface is the grid triangulated with a fixed diagonal per cell:
  (ix,iy)-(ix+1,iy)-(ix+1,iy+1) and (ix,iy)-(ix+1,iy+1)-(ix,iy+1).
- Patch.origin is the world (x, y) of local (0, 0), i.e. the centre of the south-west cell.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.merge import merge
from scipy import ndimage


@dataclass
class Patch:
    dsm: np.ndarray            # float32 (H, W) surface incl. buildings and trees
    dtm: np.ndarray            # float32 (H, W) bare ground
    rgb: np.ndarray | None     # uint8 (h, w, 3) texture over the patch extent, row 0 = south
    cell: float
    origin: tuple[float, float]
    crs: str
    name: str
    cover: np.ndarray | None = None   # uint8 (H, W): 0 open ground, 1 trees (not in dsm), 2 building (in dsm)

    @property
    def shape(self) -> tuple[int, int]:
        return self.dsm.shape

    @property
    def extent_m(self) -> tuple[float, float]:
        """Width and height of the patch in metres, cell edge to cell edge."""
        h, w = self.dsm.shape
        return w * self.cell, h * self.cell


def _read_window(paths, x0, y0, size_m, res, resampling) -> np.ndarray:
    """Mosaic `paths` over the square window and return it north-up as float32 (bands, rows, cols)."""
    arr, _ = merge([str(p) for p in paths], bounds=(x0, y0, x0 + size_m, y0 + size_m), res=res,
                   nodata=np.nan, dtype="float32", resampling=resampling)
    return arr


def fill_nodata(dsm: np.ndarray, dtm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """DTM holes <- nearest valid DTM; DSM holes (water) <- DTM; anything left <- nearest."""
    dtm = _nearest_fill(dtm)
    dsm = np.where(np.isnan(dsm), dtm, dsm)
    return _nearest_fill(dsm).astype(np.float32), dtm.astype(np.float32)


def _nearest_fill(a: np.ndarray) -> np.ndarray:
    bad = np.isnan(a)
    if not bad.any():
        return a
    if bad.all():
        raise ValueError("array has no valid cells")
    idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def make_patch(dsm_paths, dtm_paths, rgb_path, x0: float, y0: float, size_m: float, cell: float,
               crs: str, name: str, rgb_res: float = 0.5, building_min_m: float = 1.5,
               tree_min_m: float = 2.0, building_mask: np.ndarray | None = None) -> Patch:
    """Cut a square patch with south-west corner (x0, y0) from tiles, resampled to `cell` by mean.

    The returned `dsm` is the VISIBILITY SURFACE: bare ground plus buildings, without trees. Buildings are cells
    where the raw DTM has no data (AHN drops building points from the ground model) and the DSM stands
    > building_min_m above the filled ground; `building_mask` (south-up, e.g. rasterised BAG footprints) replaces
    the no-data test when given, because dense tree rows can leave DTM holes too. Trees (DSM > tree_min_m above
    ground, not a building) are marked in `cover`.
    """
    dsm = _read_window(dsm_paths, x0, y0, size_m, cell, Resampling.average)[0][::-1]
    dtm = _read_window(dtm_paths, x0, y0, size_m, cell, Resampling.average)[0][::-1]
    dtm_hole = np.isnan(dtm)
    dsm, dtm = fill_nodata(np.ascontiguousarray(dsm), np.ascontiguousarray(dtm))
    above = dsm - dtm
    footprint = dtm_hole if building_mask is None else building_mask
    building = np.ascontiguousarray(footprint & (above > building_min_m))
    trees = ~building & (above > tree_min_m)
    cover = np.where(building, 2, np.where(trees, 1, 0)).astype(np.uint8)
    dsm = np.where(building, dsm, dtm).astype(np.float32)
    rgb = None
    if rgb_path is not None:
        t = _read_window([rgb_path], x0, y0, size_m, rgb_res, Resampling.average)
        rgb = np.ascontiguousarray(np.nan_to_num(t[:3]).transpose(1, 2, 0)[::-1]).clip(0, 255).astype(np.uint8)
    return Patch(dsm=dsm, dtm=dtm, rgb=rgb, cell=cell, origin=(x0 + cell / 2, y0 + cell / 2), crs=crs, name=name,
                 cover=cover)


def save_patch(p: Patch, path) -> None:
    np.savez(path, dsm=p.dsm, dtm=p.dtm, rgb=p.rgb if p.rgb is not None else np.zeros((0, 0, 3), np.uint8),
             cell=p.cell, origin=np.array(p.origin), crs=p.crs, name=p.name,
             cover=p.cover if p.cover is not None else np.zeros((0, 0), np.uint8))


def load_patch(path) -> Patch:
    d = np.load(path)
    rgb = d["rgb"] if d["rgb"].size else None
    cover = d["cover"] if "cover" in d and d["cover"].size else None
    return Patch(dsm=d["dsm"], dtm=d["dtm"], rgb=rgb, cell=float(d["cell"]),
                 origin=tuple(float(v) for v in d["origin"]), crs=str(d["crs"]), name=str(d["name"]), cover=cover)


def height_at(z: np.ndarray, cell: float, x, y) -> np.ndarray:
    """Surface height at local (x, y), exact on the triangulated grid. Points are clamped to the grid."""
    h, w = z.shape
    u = np.clip(np.asarray(x, dtype=np.float64) / cell, 0, w - 1)
    v = np.clip(np.asarray(y, dtype=np.float64) / cell, 0, h - 1)
    ix = np.minimum(np.floor(u).astype(np.int64), w - 2)
    iy = np.minimum(np.floor(v).astype(np.int64), h - 2)
    fx, fy = u - ix, v - iy
    z00, z10 = z[iy, ix], z[iy, ix + 1]
    z01, z11 = z[iy + 1, ix], z[iy + 1, ix + 1]
    lower = z00 + fx * (z10 - z00) + fy * (z11 - z10)
    upper = z00 + fy * (z01 - z00) + fx * (z11 - z01)
    return np.where(fx >= fy, lower, upper)


def grid_mesh(z: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertices (N,3), faces (M,3) and texture coords (N,2) of the triangulated grid.

    uv is (east, north) in [0, 1] over the patch extent (cell edge to cell edge).
    """
    h, w = z.shape
    iy, ix = np.mgrid[0:h, 0:w]
    verts = np.stack([ix * cell, iy * cell, z], axis=-1).reshape(-1, 3).astype(np.float32)
    uv = np.stack([(ix + 0.5) / w, (iy + 0.5) / h], axis=-1).reshape(-1, 2).astype(np.float32)
    a = (iy[:-1, :-1] * w + ix[:-1, :-1]).ravel()
    b, c, d = a + 1, a + w + 1, a + w
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]).astype(np.int32)
    return verts, faces, uv


def obstacle_distance(p: Patch, obstacle_min_m: float = 2.0) -> np.ndarray:
    """Metres from each cell to the nearest obstacle cell in the visibility surface (dsm - dtm > obstacle_min_m)."""
    obstacle = (p.dsm - p.dtm) > obstacle_min_m
    if not obstacle.any():
        return np.full(p.dsm.shape, np.inf, dtype=np.float32)
    return (ndimage.distance_transform_edt(~obstacle) * p.cell).astype(np.float32)


def bare_ground(p: Patch, max_m: float = 0.3) -> np.ndarray:
    """Cells of open ground: nothing in the visibility surface on top, and not under trees."""
    open_ = (p.dsm - p.dtm) < max_m
    return open_ & (p.cover == 0) if p.cover is not None else open_
