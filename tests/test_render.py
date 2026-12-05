import numpy as np
import pytest

from sightline.los import is_visible
from sightline.render import Cam, Renderer, draw_overlay, fit_camera, project, render_topdown
from sightline.terrain import Patch, height_at


def make_patch(z, name="syn"):
    h, w = z.shape
    rgb = np.full((h * 2, w * 2, 3), 120, np.uint8)
    rgb[::20] = 60                       # grid lines so the texture is not flat
    return Patch(dsm=z.astype(np.float32), dtm=z.astype(np.float32), rgb=rgb, cell=1.0, origin=(0.0, 0.0),
                 crs="local", name=name)


@pytest.fixture(scope="module")
def pillar():
    z = np.zeros((200, 200), np.float32)
    z[99:102, 99:102] = 40.0             # 2 x 2 m plateau at 40 m around (100, 100)
    p = make_patch(z)
    return p, Renderer(p)


@pytest.fixture(scope="module")
def ridge():
    y = np.arange(300)
    z = np.tile((35.0 * np.exp(-((y - 150) / 12.0) ** 2))[:, None], (1, 300)).astype(np.float32)
    p = make_patch(z, "ridge")
    return p, Renderer(p)


def test_project_matches_depth(pillar):
    p, r = pillar
    cam = Cam(pos=np.array([100.0, -50.0, 120.0]), look_at=np.array([100.0, 100.0, 20.0]))
    rgb, depth = r.render(cam)
    assert rgb.shape == (768, 1024, 3) and depth.shape == (768, 1024)
    uv, d = project(cam, np.array([[100.0, 100.0, 40.0]]))
    u, v = int(round(uv[0, 0])), int(round(uv[0, 1]))
    assert 0 <= u < 1024 and 0 <= v < 768
    assert abs(depth[v, u] - d[0]) / d[0] < 0.01


def test_topdown_orientation():
    z = np.zeros((200, 200), np.float32)
    yy, xx = np.mgrid[0:200, 0:200]
    z += 60 * np.exp(-(((xx - 160) / 20.0) ** 2 + ((yy - 160) / 20.0) ** 2))    # hill in the NE (row 0 = south)
    p = make_patch(z)
    img = np.asarray(render_topdown(p, [], center_xy=(100, 100), half_size_m=100, size=400).convert("L"), float)
    q = {"ne": img[:200, 200:], "nw": img[:200, :200], "se": img[200:, 200:], "sw": img[200:, :200]}
    stds = {k: v.std() for k, v in q.items()}
    assert max(stds, key=stds.get) == "ne"


def test_solver_c_agrees(ridge):
    p, r = ridge
    rng = np.random.default_rng(0)
    n = agree = 0
    while n < 200:
        t = np.array([rng.uniform(20, 280), rng.uniform(20, 280), 0.0])
        t[2] = height_at(p.dsm, 1.0, t[0], t[1]) + 1.5
        d = np.array([rng.uniform(20, 280), rng.uniform(20, 280), 0.0])
        d[2] = height_at(p.dsm, 1.0, d[0], d[1]) + rng.uniform(5, 60)
        vis, clr = is_visible(p.dsm, 1.0, t, d, curvature=False)
        if abs(clr) < 1.0 or np.linalg.norm(t - d) < 20:
            continue
        n += 1
        agree += r.drone_sees(d, t) == vis
    assert agree >= 198


def test_overlay_hides_stem_behind_hill(ridge):
    p, r = ridge
    cam = Cam(pos=np.array([150.0, 20.0, 30.0]), look_at=np.array([150.0, 200.0, 0.0]))
    rgb, depth = r.render(cam)
    ground = np.array([150.0, 200.0, height_at(p.dsm, 1.0, 150.0, 200.0)])
    assert not is_visible(p.dsm, 1.0, cam.pos, ground + [0, 0, 1.5], curvature=False)[0]
    img, boxes = draw_overlay(rgb, depth, cam, [dict(label="A", kind="target", ground_xyz=ground)])
    out = np.asarray(img)
    uv, _ = project(cam, ground[None])
    u, v = int(round(uv[0, 0])), int(round(uv[0, 1]))
    assert np.array_equal(out[v, u], rgb[v, u])          # hidden base: nothing drawn there
    bx0, by0, bx1, by1 = boxes[0]
    cu, cv = int((bx0 + bx1) / 2), int((by0 + by1) / 2)
    assert not np.array_equal(out[cv, cu], rgb[cv, cu])  # label head always drawn


def test_fit_camera_keeps_points_in_frame():
    pts = np.array([[0.0, 0, 0], [400, 0, 0], [200, 300, 50], [100, -200, 120]])
    cam = fit_camera(pts.mean(0), az_deg=200, pitch_deg=40, pts=pts)
    uv, d = project(cam, pts)
    assert (d > 0).all()
    assert (uv[:, 0] >= 24).all() and (uv[:, 0] <= 1024 - 24).all()
    assert (uv[:, 1] >= 24 + 70).all() and (uv[:, 1] <= 768 - 24).all()
