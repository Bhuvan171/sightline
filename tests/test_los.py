import numpy as np
from hypothesis import given, settings, strategies as st
from scipy import ndimage

from sightline.los import R_EFF, critical_height, fresnel_class, is_visible, surface_profile
from sightline.terrain import height_at


def smooth_grid(seed: int, n: int = 40, amp: float = 30.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = ndimage.zoom(rng.normal(size=(6, 6)), n / 6, order=3)[:n, :n] * amp
    return z.astype(np.float32)


coord = st.floats(1.0, 38.0)


def test_profile_breakpoints_are_exact():
    z = smooth_grid(3)
    s, h = surface_profile(z, 1.0, (2.3, 4.1), (35.7, 30.2))
    assert s[0] == 0 and s[-1] == 1 and np.all(np.diff(s) > 0)
    x = 2.3 + s * (35.7 - 2.3)
    y = 4.1 + s * (30.2 - 4.1)
    np.testing.assert_allclose(h, height_at(z, 1.0, x, y), atol=1e-5)
    # between breakpoints the surface is linear: midpoints match linear interpolation
    sm = (s[:-1] + s[1:]) / 2
    hm = height_at(z, 1.0, 2.3 + sm * 33.4, 4.1 + sm * 26.1)
    np.testing.assert_allclose(hm, (h[:-1] + h[1:]) / 2, atol=1e-4)


def test_flat_always_visible():
    z = np.zeros((50, 50), np.float32)
    vis, clr = is_visible(z, 1.0, (5, 5, 0.5), (45, 40, 1.0))
    assert vis and clr > 0


def test_wall_blocks():
    z = np.zeros((50, 50), np.float32)
    z[:, 25] = 20.0
    vis, clr = is_visible(z, 1.0, (5, 20, 1.5), (45, 20, 10.0))
    assert not vis and clr < 0


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 50), coord, coord, coord, coord, st.floats(0, 60))
def test_symmetry(seed, ax, ay, bx, by, hb):
    z = smooth_grid(seed)
    a = (ax, ay, float(height_at(z, 1.0, ax, ay)) + 1.5)
    b = (bx, by, float(height_at(z, 1.0, bx, by)) + hb)
    v1, c1 = is_visible(z, 1.0, a, b)
    v2, c2 = is_visible(z, 1.0, b, a)
    assert np.isclose(c1, c2, atol=1e-6)
    if abs(c1) > 1e-6:
        assert v1 == v2


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 50), coord, coord, coord, coord, st.floats(0, 60), st.floats(0.01, 40))
def test_altitude_monotone(seed, ax, ay, bx, by, hb, dh):
    z = smooth_grid(seed)
    a = (ax, ay, float(height_at(z, 1.0, ax, ay)) + 1.5)
    zb = float(height_at(z, 1.0, bx, by)) + hb
    if is_visible(z, 1.0, a, (bx, by, zb))[0]:
        assert is_visible(z, 1.0, a, (bx, by, zb + dh))[0]


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 50), coord, coord, coord, coord)
def test_critical_height_consistency(seed, ax, ay, bx, by):
    z = smooth_grid(seed)
    t = (ax, ay, float(height_at(z, 1.0, ax, ay)) + 1.5)
    zs, sb = critical_height(z, 1.0, t, (bx, by))
    if np.isfinite(zs) and np.hypot(ax - bx, ay - by) > 2:
        assert is_visible(z, 1.0, t, (bx, by, zs + 0.01))[0]
        assert not is_visible(z, 1.0, t, (bx, by, zs - 0.01))[0]
        assert 0 < sb < 1


def test_thin_peak_not_missed():
    z = np.zeros((21, 21), np.float32)
    z[10, 10] = 30.0                       # one raised vertex
    a, b = (0.0, 10.3), (20.0, 10.3)       # passes 0.3 m beside the vertex
    xs = np.linspace(0, 20, 200001)
    true_max = height_at(z, 1.0, xs, np.full_like(xs, 10.3)).max()
    assert true_max > 15                   # a 1 m step sampler at x=k+0.5 would see < true_max
    assert not is_visible(z, 1.0, (*a, true_max - 0.2), (*b, true_max - 0.2), curvature=False)[0]
    assert is_visible(z, 1.0, (*a, true_max + 0.2), (*b, true_max + 0.2), curvature=False)[0]


def test_curvature_drop():
    # 15 km flat line at 30 m cells: mid-path earth bulge = 7500^2 / (2 R_EFF) ~ 3.84 m
    z = np.zeros((3, 520), np.float32)
    bulge = 7500.0 ** 2 / (2 * R_EFF)
    assert abs(bulge - 3.84) < 0.05
    v3, c3 = is_visible(z, 30.0, (0, 30, 3.0), (15000, 30, 3.0))
    assert not v3 and abs(c3 - (3.0 - bulge)) < 0.05
    assert is_visible(z, 30.0, (0, 30, 4.0), (15000, 30, 4.0))[0]
    assert is_visible(z, 30.0, (0, 30, 3.0), (15000, 30, 3.0), curvature=False)[0]


def test_fresnel_radius_case():
    # 2 km flat link at 2.4 GHz: r_mid ~ 7.9 m, 0.6 r ~ 4.7 m
    z = np.zeros((3, 2010), np.float32)
    assert fresnel_class(z, 1.0, (0, 1, 10.0), (2000, 1, 10.0)) == "clear"
    assert fresnel_class(z, 1.0, (0, 1, 4.0), (2000, 1, 4.0)) == "fresnel"
    zw = z.copy()
    zw[:, 1000] = 20.0
    assert fresnel_class(zw, 1.0, (0, 1, 10.0), (2000, 1, 10.0)) == "blocked"
