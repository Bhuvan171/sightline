"""Solver B: ray casting against the exact triangulated mesh (Open3D BVH), independent of Solver A's grid walk.

No earth curvature here: it is checked against Solver A with curvature switched off, and items are only kept
when the decision does not depend on it (altitude margins of >= 5 m dwarf the < 0.3 m NL bulge).
"""
from __future__ import annotations

import numpy as np
import open3d as o3d

from sightline.terrain import grid_mesh


class MeshCaster:
    def __init__(self, z: np.ndarray, cell: float, nthreads: int = 4):
        self.nthreads = nthreads
        verts, faces, _ = grid_mesh(z, cell)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(verts), o3d.core.Tensor(faces.astype(np.uint32)))

    def visible(self, a_xyz: np.ndarray, b_xyz: np.ndarray) -> np.ndarray:
        """For each row, True if the straight segment b -> a hits no triangle before reaching a."""
        a = np.atleast_2d(np.asarray(a_xyz, np.float64))
        b = np.atleast_2d(np.asarray(b_xyz, np.float64))
        d = a - b
        dist = np.linalg.norm(d, axis=1)
        rays = np.hstack([b, d / dist[:, None]]).astype(np.float32)
        t = self.scene.cast_rays(o3d.core.Tensor(rays), nthreads=self.nthreads)["t_hit"].numpy()
        return ~(t < dist - 1e-3)
