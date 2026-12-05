import numpy as np

from sightline.los import is_visible
from sightline.raycast import MeshCaster
from sightline.terrain import height_at
from tests.test_los import smooth_grid


def test_agrees_with_solver_a():
    rng = np.random.default_rng(7)
    total = agree = 0
    for seed in (1, 2, 3):
        z = smooth_grid(seed, n=60, amp=25.0)
        caster = MeshCaster(z, 1.0)
        a = np.column_stack([rng.uniform(1, 58, 500), rng.uniform(1, 58, 500), np.zeros(500)])
        b = np.column_stack([rng.uniform(1, 58, 500), rng.uniform(1, 58, 500), np.zeros(500)])
        a[:, 2] = height_at(z, 1.0, a[:, 0], a[:, 1]) + 1.5
        b[:, 2] = height_at(z, 1.0, b[:, 0], b[:, 1]) + rng.uniform(0, 60, 500)
        vis_b = caster.visible(a, b)
        for i in range(500):
            vis_a, clr = is_visible(z, 1.0, a[i], b[i], curvature=False)
            if abs(clr) > 0.05:
                total += 1
                agree += vis_a == vis_b[i]
    assert total > 1000
    assert agree == total


def test_wall_blocks_ray():
    z = np.zeros((40, 40), np.float32)
    z[:, 20] = 30.0
    c = MeshCaster(z, 1.0)
    assert not c.visible(np.array([[5.0, 20, 1.5]]), np.array([[35.0, 20, 10.0]]))[0]
    assert c.visible(np.array([[5.0, 20, 1.5]]), np.array([[15.0, 20, 10.0]]))[0]
