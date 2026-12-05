import numpy as np
import pytest

from sightline.raycast import MeshCaster
from sightline.render import Cam, Renderer, project
from sightline.scene import label_scene, prepare_masks, sample_scene
from sightline.terrain import Patch

CFG = dict(target_eye_m=1.5, bare_ground_max_m=0.3, obstacle_min_m=2.0, target_obstacle_dist_m=4.0,
           drone_clear_dsm_m=5.0, pitch_deg=[25, 55], image=dict(width=1024, height=768, hfov_deg=60, margin_px=24),
           margins=dict(min=5.0))
RC = dict(cell=1.0, target_radius_m=[40, 180], target_sep_m=30, drone_dist_m=[150, 320], agl_m=[30, 120],
          center_jitter_m=50)


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:800, 0:800]
    dtm = (25 * np.sin(xx / 70.0) * np.cos(yy / 90.0) + 30 * np.exp(-((yy - 400) / 40.0) ** 2)).astype(np.float32)
    dsm = dtm.copy()
    for _ in range(120):                                   # buildings / tree blocks
        x, y = rng.integers(20, 780, 2)
        dsm[y:y + 8, x:x + 8] += 9.0
    rgb = np.full((800, 800, 3), 110, np.uint8)
    p = Patch(dsm=dsm, dtm=dtm, rgb=rgb, cell=1.0, origin=(0.0, 0.0), crs="local", name="syn")
    return p, prepare_masks(p, CFG), MeshCaster(dsm, 1.0), Renderer(p)


def _scenes(world, theta_bin, n=6, seed=1):
    p, masks, _, _ = world
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(200):
        s = sample_scene(p, masks, rng, CFG, RC, theta_bin)
        if s is not None:
            out.append(s)
        if len(out) == n:
            break
    assert len(out) == n
    return out


def test_targets_on_bare_ground(world):
    p, masks, _, _ = world
    for s in _scenes(world, (0, 45)):
        for t in s["targets"]:
            ix, iy = int(round(t["xy"][0])), int(round(t["xy"][1]))
            assert p.dsm[iy, ix] - p.dtm[iy, ix] < 0.3
            assert masks["obstacle_dist"][iy, ix] >= 4.0


@pytest.mark.parametrize("theta_bin", [(0, 45), (90, 135), (135, 180)])
def test_theta_in_bin(world, theta_bin):
    for s in _scenes(world, theta_bin, n=4):
        assert theta_bin[0] <= s["theta"] <= theta_bin[1]


def test_all_markers_in_frame(world):
    for s in _scenes(world, (45, 90)):
        cam = Cam(**s["camera"]["cam"])
        pts = [t["ground"] for t in s["targets"]] + [s["drone"]["ground"], s["drone"]["xyz"]]
        uv, d = project(cam, np.array(pts))
        assert (d > 0).all()
        assert (uv[:, 0] >= 24).all() and (uv[:, 0] <= 1000).all()
        assert (uv[:, 1] >= 24).all() and (uv[:, 1] <= 744).all()


def test_margin_definition(world):
    p, masks, caster, renderer = world
    for s in _scenes(world, (135, 180), n=4):
        s = label_scene(s, p, caster, renderer, CFG)
        for t in s["targets"]:
            assert np.isclose(t["margin"], s["drone"]["agl"] - t["h_star"])
            assert t["drone_vis"] == (t["margin"] > 0)
            assert set(t["agree"]) == {"a", "b", "c"}
            assert isinstance(t["cam_vis"], bool)


def test_targets_cover_visibility_combos(world):
    """Targets are chosen so drone-visibility and camera-visibility vary independently within scenes."""
    from sightline.los import is_visible
    p, masks, _, _ = world
    rng = np.random.default_rng(11)
    cfg = dict(CFG, pitch_deg=[10, 30])
    combos, per_scene = set(), []
    n = 0
    for _ in range(300):
        s = sample_scene(p, masks, rng, cfg, RC, (90, 180))
        if s is None:
            continue
        cam = np.array(s["camera"]["cam"]["pos"])
        c = {(is_visible(p.dsm, 1.0, t["eye"], s["drone"]["xyz"])[0], is_visible(p.dsm, 1.0, cam, t["eye"])[0])
             for t in s["targets"]}
        combos |= c
        per_scene.append(len(c))
        n += 1
        if n == 15:
            break
    assert combos == {(True, True), (True, False), (False, True), (False, False)}
    assert np.mean(per_scene) >= 2.0


LEG = dict(gap_m=3.0, gap_px=6.0)


def test_evidence_gap_is_line_minus_surface_at_deciding_point(world):
    """The evidence gap is how far the sight line passes above (+) or under (-) the surface at the deciding point;
    its sign is the answer, and it is also reported in camera pixels."""
    from sightline.los import bulge, critical_height, is_visible
    from sightline.scene import evidence
    from sightline.terrain import height_at
    p, _, _, _ = world
    n = 0
    for s in _scenes(world, (45, 90), n=4):
        cam = Cam(**s["camera"]["cam"])
        d = np.array(s["drone"]["xyz"])
        for t in s["targets"]:
            e = np.array(t["eye"])
            z, sb = critical_height(p.dsm, p.cell, e, d[:2])
            gm, gp = evidence(cam, e, d[:2], d[2], z, sb)
            bxy = e[:2] + sb * (d[:2] - e[:2])
            dist = float(np.hypot(*(d[:2] - e[:2])))
            surf = float(height_at(p.dsm, p.cell, np.array([bxy[0]]), np.array([bxy[1]]))[0]
                         + bulge(np.array([sb]), dist)[0])
            assert np.isclose(gm, e[2] + sb * (d[2] - e[2]) - surf, atol=1e-4)
            if abs(gm) > 1e-3:
                assert (gm > 0) == is_visible(p.dsm, p.cell, e, d)[0]
            assert gp >= 0
            n += 1
    assert n >= 8


def test_ok_targets_are_legible(world):
    p, masks, caster, renderer = world
    cfg = dict(CFG, legible=LEG)
    n = 0
    for s in _scenes(world, (90, 135), n=6):
        s = label_scene(s, p, caster, renderer, cfg)
        for t in s["targets"]:
            assert {"gap_m", "gap_px"} <= set(t)
            if t["ok"]:
                assert abs(t["gap_m"]) >= LEG["gap_m"] and t["gap_px"] >= LEG["gap_px"]
                n += 1
    assert n > 0


def test_sampler_prefers_legible_targets(world):
    """With a legibility rule the sampler picks targets whose answer the picture shows."""
    p, masks, caster, renderer = world
    rng = np.random.default_rng(3)
    rc = dict(RC, legible=LEG, min_legible_targets=2)
    cfg = dict(CFG, legible=LEG)
    n = 0
    for _ in range(300):
        s = sample_scene(p, masks, rng, cfg, rc, (45, 135))
        if s is None:
            continue
        s = label_scene(s, p, caster, renderer, cfg)
        leg = [abs(t["gap_m"]) >= LEG["gap_m"] and t["gap_px"] >= LEG["gap_px"] for t in s["targets"]]
        assert sum(leg) >= 2
        n += 1
        if n == 5:
            break
    assert n == 5
