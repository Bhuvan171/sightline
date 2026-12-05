import numpy as np
import rasterio
from rasterio.transform import from_origin

from sightline.terrain import (
    Patch,
    fill_nodata,
    grid_mesh,
    height_at,
    load_patch,
    make_patch,
    obstacle_distance,
    save_patch,
)


def _write_tif(path, arr_north_up, x_left, y_top, res, nodata=None):
    h, w = arr_north_up.shape
    with rasterio.open(
        path, "w", driver="GTiff", height=h, width=w, count=1, dtype="float32",
        crs="EPSG:28992", transform=from_origin(x_left, y_top, res, res), nodata=nodata,
    ) as ds:
        ds.write(arr_north_up.astype("float32"), 1)


def test_height_at_vertices():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(7, 9)).astype(np.float32)
    iy, ix = np.mgrid[0:7, 0:9]
    got = height_at(z, 2.0, ix.ravel() * 2.0, iy.ravel() * 2.0)
    np.testing.assert_allclose(got, z.ravel(), atol=1e-5)


def test_height_at_triangle_plane():
    # row 0 = south. z[1,1] (north-east corner) = 10, rest 0.
    z = np.array([[0, 0], [0, 10]], dtype=np.float32)
    # lower-right triangle (fx >= fy): (0,0),(1,0),(1,1)
    assert np.isclose(height_at(z, 1.0, np.array([0.75]), np.array([0.25]))[0], 2.5)
    # upper-left triangle (fx < fy): (0,0),(1,1),(0,1)
    assert np.isclose(height_at(z, 1.0, np.array([0.25]), np.array([0.75]))[0], 2.5)
    # on the diagonal both formulas agree
    assert np.isclose(height_at(z, 1.0, np.array([0.5]), np.array([0.5]))[0], 5.0)


def test_grid_mesh_matches_height_at():
    rng = np.random.default_rng(1)
    z = rng.normal(scale=5, size=(20, 30)).astype(np.float32)
    v, f, uv = grid_mesh(z, 1.5)
    assert v.shape == (600, 3) and f.shape == (2 * 19 * 29, 3) and uv.shape == (600, 2)
    c = v[f[::50]].mean(axis=1)
    np.testing.assert_allclose(height_at(z, 1.5, c[:, 0], c[:, 1]), c[:, 2], atol=1e-4)
    # faces point up (counter-clockwise seen from above)
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert (n[:, 2] > 0).all()


def test_fill_nodata():
    dsm = np.full((10, 10), 5.0, dtype=np.float32)
    dtm = np.full((10, 10), 3.0, dtype=np.float32)
    dsm[2:5, 2:5] = np.nan          # water in DSM -> from DTM
    dtm[7, 7] = np.nan              # building hole in DTM -> nearest
    dsm[7, 7] = np.nan
    dsm2, dtm2 = fill_nodata(dsm, dtm)
    assert not np.isnan(dsm2).any() and not np.isnan(dtm2).any()
    assert np.allclose(dsm2[2:5, 2:5], 3.0)
    assert np.isclose(dtm2[7, 7], 3.0) and np.isclose(dsm2[7, 7], 3.0)


def test_orientation_ne_hill(tmp_path):
    # 100 x 100 m at 1 m, north-up raster, hill in the NE corner (top-right of the array)
    a = np.zeros((100, 100), dtype=np.float32)
    a[5:20, 80:95] = 50.0
    _write_tif(tmp_path / "dsm.tif", a, 1000.0, 2100.0, 1.0)
    _write_tif(tmp_path / "dtm.tif", a, 1000.0, 2100.0, 1.0)
    p = make_patch([tmp_path / "dsm.tif"], [tmp_path / "dtm.tif"], None,
                   x0=1000.0, y0=2000.0, size_m=100.0, cell=1.0, crs="EPSG:28992", name="t")
    iy, ix = np.unravel_index(np.argmax(p.dsm), p.dsm.shape)
    assert ix > 70 and iy > 70           # east and north
    assert p.dsm.shape == (100, 100)
    assert p.origin == (1000.5, 2000.5)


def test_mosaic_two_tiles(tmp_path):
    left = np.tile(np.linspace(0, 49, 50, dtype=np.float32), (40, 1))
    right = np.tile(np.linspace(50, 99, 50, dtype=np.float32), (40, 1))
    _write_tif(tmp_path / "a.tif", left, 0.0, 40.0, 1.0)
    _write_tif(tmp_path / "b.tif", right, 50.0, 40.0, 1.0)
    paths = [tmp_path / "a.tif", tmp_path / "b.tif"]
    p = make_patch(paths, paths, None, x0=30.0, y0=0.0, size_m=40.0, cell=1.0, crs="EPSG:28992", name="m")
    assert not np.isnan(p.dsm).any()
    row = p.dsm[10]
    assert np.all(np.diff(row) > 0.5) and np.all(np.diff(row) < 1.5)   # continuous across the seam


def test_make_patch_resamples_by_mean(tmp_path):
    a = np.zeros((4, 4), dtype=np.float32)
    a[0:2, 0:2] = [[1, 2], [3, 4]]       # NW 1x1 m block at 0.5 m
    _write_tif(tmp_path / "d.tif", a, 0.0, 2.0, 0.5)
    p = make_patch([tmp_path / "d.tif"], [tmp_path / "d.tif"], None, x0=0.0, y0=0.0, size_m=2.0, cell=1.0,
                   crs="EPSG:28992", name="r")
    assert p.dsm.shape == (2, 2)
    assert np.isclose(p.dsm[1, 0], 2.5)  # NW cell is row 1 (north) col 0 (west)


def test_save_load_roundtrip(tmp_path):
    z = np.arange(12, dtype=np.float32).reshape(3, 4)
    p = Patch(dsm=z, dtm=z - 1, rgb=np.zeros((6, 8, 3), np.uint8), cell=1.0, origin=(1.0, 2.0),
              crs="EPSG:28992", name="x")
    save_patch(p, tmp_path / "p.npz")
    q = load_patch(tmp_path / "p.npz")
    assert q.name == "x" and q.origin == (1.0, 2.0) and np.array_equal(q.dtm, p.dtm) and q.rgb.shape == (6, 8, 3)


def test_obstacle_distance():
    z = np.zeros((20, 20), dtype=np.float32)
    dsm = z.copy()
    dsm[10, 10] = 8.0
    p = Patch(dsm=dsm, dtm=z, rgb=None, cell=1.0, origin=(0.0, 0.0), crs="x", name="o")
    d = obstacle_distance(p)
    assert d[10, 10] == 0 and np.isclose(d[10, 14], 4.0)


def test_surface_keeps_buildings_drops_trees(tmp_path):
    """AHN DTM has no data under buildings; trees have ground returns. Visibility surface = ground + buildings."""
    dtm = np.full((40, 40), 10.0, dtype=np.float32)
    dsm = dtm.copy()
    dsm[5:12, 5:12] = 18.0          # building
    dtm[5:12, 5:12] = np.nan        # ... AHN DTM has no ground there
    dsm[25:32, 25:32] = 25.0        # trees: DTM still valid underneath
    _write_tif(tmp_path / "dsm.tif", dsm, 0.0, 40.0, 1.0)
    _write_tif(tmp_path / "dtm.tif", dtm, 0.0, 40.0, 1.0, nodata=np.nan)
    p = make_patch([tmp_path / "dsm.tif"], [tmp_path / "dtm.tif"], None, x0=0.0, y0=0.0, size_m=40.0, cell=1.0,
                   crs="EPSG:28992", name="s")
    # north-up rows 5:12 -> south-up rows 28:35 ; rows 25:32 -> 8:15
    assert np.allclose(p.dsm[30, 8], 18.0) and p.cover[30, 8] == 2          # building kept
    assert np.allclose(p.dsm[10, 28], 10.0) and p.cover[10, 28] == 1        # trees removed, marked
    assert p.cover[20, 20] == 0 and np.allclose(p.dsm[20, 20], 10.0)
    assert np.allclose(p.dtm[30, 8], 10.0)                                   # ground filled under building


def test_building_mask_overrides_dtm_holes(tmp_path):
    """With authoritative footprints, a DTM hole under dense trees is NOT a building."""
    dtm = np.full((40, 40), 10.0, dtype=np.float32)
    dsm = dtm.copy()
    dsm[5:12, 5:12] = 18.0
    dtm[5:12, 5:12] = np.nan                      # building (in footprints)
    dsm[25:32, 25:32] = 25.0
    dtm[25:32, 25:32] = np.nan                    # dense trees: also a DTM hole, but no footprint
    _write_tif(tmp_path / "dsm.tif", dsm, 0.0, 40.0, 1.0)
    _write_tif(tmp_path / "dtm.tif", dtm, 0.0, 40.0, 1.0, nodata=np.nan)
    mask = np.zeros((40, 40), bool)
    mask[28:35, 5:12] = True                      # south-up rows of the building
    p = make_patch([tmp_path / "dsm.tif"], [tmp_path / "dtm.tif"], None, x0=0.0, y0=0.0, size_m=40.0, cell=1.0,
                   crs="EPSG:28992", name="m", building_mask=mask)
    assert p.cover[30, 8] == 2 and np.isclose(p.dsm[30, 8], 18.0)
    assert p.cover[10, 28] == 1 and np.isclose(p.dsm[10, 28], 10.0)
