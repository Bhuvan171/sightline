"""Solver A: exact line of sight over the triangulated grid.

Along a straight segment the triangulated surface is piecewise linear, with breakpoints where the segment
crosses grid lines (u = k, v = k) or cell diagonals (u - v = m), u = x / cell, v = y / cell. The line of sight
is also linear, so the clearance (line minus surface) reaches its minimum at a breakpoint: checking the
breakpoints is exact, with no sampling step that could skip a thin peak.

Earth curvature with standard refraction (k = 0.13) is applied as the usual path-profile bulge
s (1 - s) D^2 / (2 R_eff) added to the surface.
"""
from __future__ import annotations

import numpy as np

from sightline.terrain import height_at

R_EFF = 6_371_000 / (1 - 0.13)
C_LIGHT = 299_792_458.0


def _crossings(p0: float, p1: float) -> np.ndarray:
    """Fractions s in (0, 1) where p0 + s (p1 - p0) is an integer."""
    if p0 == p1:
        return np.empty(0)
    lo, hi = sorted((p0, p1))
    k = np.arange(np.floor(lo) + 1, np.ceil(hi))
    return (k - p0) / (p1 - p0)


def surface_profile(z: np.ndarray, cell: float, a_xy, b_xy) -> tuple[np.ndarray, np.ndarray]:
    """Breakpoint fractions s (0 at a, 1 at b, sorted, endpoints included) and surface heights there."""
    u0, v0 = a_xy[0] / cell, a_xy[1] / cell
    u1, v1 = b_xy[0] / cell, b_xy[1] / cell
    s = np.concatenate([[0.0, 1.0], _crossings(u0, u1), _crossings(v0, v1), _crossings(u0 - v0, u1 - v1)])
    s = np.unique(np.round(s, 12))
    s = s[(s >= 0) & (s <= 1)]
    x = a_xy[0] + s * (b_xy[0] - a_xy[0])
    y = a_xy[1] + s * (b_xy[1] - a_xy[1])
    return s, height_at(z, cell, x, y)


def bulge(s: np.ndarray, dist: float) -> np.ndarray:
    return s * (1 - s) * dist ** 2 / (2 * R_EFF)


def _clearance(z, cell, a_xyz, b_xyz, curvature, s=None):
    """Clearance (m) of the a->b line above the surface at the interior breakpoints (or given s)."""
    if s is None:
        s, h = surface_profile(z, cell, a_xyz[:2], b_xyz[:2])
    else:
        h = height_at(z, cell, a_xyz[0] + s * (b_xyz[0] - a_xyz[0]), a_xyz[1] + s * (b_xyz[1] - a_xyz[1]))
    if curvature:
        h = h + bulge(s, float(np.hypot(b_xyz[0] - a_xyz[0], b_xyz[1] - a_xyz[1])))
    line = a_xyz[2] + s * (b_xyz[2] - a_xyz[2])
    inner = (s > 0) & (s < 1)
    return s[inner], (line - h)[inner]


def is_visible(dsm: np.ndarray, cell: float, a_xyz, b_xyz, curvature: bool = True) -> tuple[bool, float]:
    """(visible, minimum clearance in metres over the interior of the segment)."""
    _, c = _clearance(dsm, cell, a_xyz, b_xyz, curvature)
    if c.size == 0:
        return True, float("inf")
    m = float(c.min())
    return m > 0, m


def critical_height(dsm: np.ndarray, cell: float, tgt_xyz, obs_xy, curvature: bool = True) -> tuple[float, float]:
    """Lowest absolute observer height z* at obs_xy from which tgt_xyz is visible (visible iff z > z*),
    and the fraction (from the target) of the point that decides it."""
    s, h = surface_profile(dsm, cell, tgt_xyz[:2], obs_xy)
    if curvature:
        h = h + bulge(s, float(np.hypot(obs_xy[0] - tgt_xyz[0], obs_xy[1] - tgt_xyz[1])))
    inner = (s > 0) & (s < 1)
    if not inner.any():
        return float("-inf"), float("nan")
    s, h = s[inner], h[inner]
    need = tgt_xyz[2] + (h - tgt_xyz[2]) / s
    i = int(np.argmax(need))
    return float(need[i]), float(s[i])


def fresnel_class(dsm: np.ndarray, cell: float, a_xyz, b_xyz, freq_hz: float = 2.4e9) -> str:
    """'blocked' (no line of sight), 'fresnel' (line of sight but < 60 % of the first Fresnel zone clear)
    or 'clear'."""
    lam = C_LIGHT / freq_hz
    d2 = float(np.hypot(b_xyz[0] - a_xyz[0], b_xyz[1] - a_xyz[1]))
    d3 = float(np.linalg.norm(np.subtract(b_xyz, a_xyz)))
    s_bp, _ = surface_profile(dsm, cell, a_xyz[:2], b_xyz[:2])
    s = np.unique(np.concatenate([s_bp, np.linspace(0, 1, max(3, int(d2 / (0.5 * cell)) + 1))]))
    s, c = _clearance(dsm, cell, a_xyz, b_xyz, True, s=s)
    if c.size == 0:
        return "clear"
    if c.min() <= 0:
        return "blocked"
    r = np.sqrt(lam * (s * d3) * ((1 - s) * d3) / d3)
    return "clear" if np.all(c >= 0.6 * r) else "fresnel"
