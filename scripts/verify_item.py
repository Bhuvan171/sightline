"""Re-verify one SightLine question live: run Solvers A, B and C, the critical height and the picture check, and
print every number.

PYOPENGL_PLATFORM=egl .venv/bin/python scripts/verify_item.py [item id]   # default: the site's first demo question
"""
import json
import sys

import numpy as np

from sightline.los import critical_height, is_visible, surface_profile, _clearance
from sightline.raycast import MeshCaster
from sightline.render import Renderer, Cam
from sightline.terrain import height_at, load_patch

item_id = sys.argv[1] if len(sys.argv) > 1 else "nl_test-69GN2_0-40033-T1-B-oblique-base-45"
split = item_id.split("-")[0]
it = next(json.loads(l) for l in open(f"data/v2/{split}/items.jsonl") if json.loads(l)["id"] == item_id)
sc = next(json.loads(l) for l in open(f"data/v2/{split}/scenes.jsonl") if json.loads(l)["scene_id"] == it["scene_id"])
tg = next(t for t in sc["targets"] if t["label"] == it["target"])
region = "nl" if split.startswith("nl") else "himalaya"
p = load_patch(f"data/patches/{region}/{sc['patch']}.npz")
d, e = np.array(sc["drone"]["xyz"]), np.array(tg["eye"])
dist = float(np.hypot(*(e[:2] - d[:2])))

print("QUESTION:", it["question"].split("Question:")[1].split("?")[0] + "?")
print(f"stored answer: {it['answer']}\n")
print(f"drone : x={d[0]:.1f} y={d[1]:.1f} z={d[2]:.1f} m  ({sc['drone']['agl']:.1f} m above ground {sc['drone']['ground'][2]:.1f})")
print(f"person: x={e[0]:.1f} y={e[1]:.1f} eyes z={e[2]:.1f} m  (ground {tg['ground'][2]:.1f} + 1.5)")
print(f"horizontal distance {dist:.1f} m, terrain grid {p.cell} m\n")

# ---- Solver A: exact walk over every grid-line / diagonal crossing
s, h = surface_profile(p.dsm, p.cell, d[:2], e[:2])
si, clr = _clearance(p.dsm, p.cell, d, e, True)
k = int(np.argmin(clr))
vis_a, mn = is_visible(p.dsm, p.cell, d, e)
print(f"SOLVER A (exact): {len(s)} breakpoints where the line crosses a grid line or cell diagonal")
print("  at each one: line height - (ground/building height + earth-curvature bulge)")
for j in sorted(set([0, k - 2, k - 1, k, k + 1, k + 2, len(si) - 1])):
    if 0 <= j < len(si):
        line = d[2] + si[j] * (e[2] - d[2])
        print(f"    {si[j] * dist:7.1f} m from drone: line {line:6.1f} m, surface {line - clr[j]:6.1f} m, "
              f"clearance {clr[j]:+6.1f} m" + ("   <- lowest" if j == k else ""))
print(f"  lowest clearance {mn:+.2f} m at {si[k] * dist:.0f} m from the drone -> visible = {vis_a}\n")

# brute force: 200,000 evenly spaced samples (what a naive checker would do)
ss = np.linspace(0, 1, 200_001)[1:-1]
_, cb = _clearance(p.dsm, p.cell, d, e, True, s=ss)
print(f"  cross-check, 200,000 evenly spaced samples: lowest clearance {cb.min():+.2f} m "
      f"(exact walk {mn:+.2f}; samples can only miss a peak, never invent one)\n")

# ---- Solver B: ray cast through the triangle mesh (different library, different algorithm)
caster = MeshCaster(p.dsm, p.cell)
vis_b = bool(caster.visible(e[None], d[None])[0])
print(f"SOLVER B (Open3D ray cast through {2 * (p.dsm.shape[0] - 1) * (p.dsm.shape[1] - 1):,} triangles): "
      f"visible = {vis_b}\n")

# ---- Solver C: render from the drone, pointed at the person
r = Renderer(p)
_, depth = r.render(Cam(pos=d, look_at=e, hfov_deg=0.5, width=129, height=129))
dc = float(depth[64, 64])
full = float(np.linalg.norm(e - d))
vis_c = r.drone_sees(d, e)
print(f"SOLVER C (GPU render, 0.5 deg view from the drone): first surface hit at the centre pixel is "
      f"{dc:.1f} m away; the person is {full:.1f} m away -> visible = {vis_c}\n")

# ---- critical height and margin
z_star, frac = critical_height(p.dsm, p.cell, e, d[:2])
h_star = z_star - sc["drone"]["ground"][2]
print(f"CRITICAL HEIGHT: the drone would need to be {h_star:.1f} m above ground to see the person;")
print(f"  it is at {sc['drone']['agl']:.1f} m -> margin {sc['drone']['agl'] - h_star:+.1f} m (must be at least 5 m either way)")
for dz in (-5, 5):
    dd = d.copy(); dd[2] = z_star + dz
    print(f"  re-check at {h_star + dz:.1f} m above ground: A={is_visible(p.dsm, p.cell, dd, e)[0]} "
          f"B={bool(caster.visible(e[None], dd[None])[0])} C={r.drone_sees(dd, e)}")
kn = it["knobs"]
print(f"\nPICTURE CHECK: at the deciding point the line is {abs(kn['gap_m']):.1f} m "
      f"{'below the ground' if it['answer'] == 'no' else 'above the ground'}, "
      f"{kn['gap_px']:.0f} px in the camera image (needs at least 5 m and 8 px)")
print(f"\nALL THREE AGREE: {len({vis_a, vis_b, vis_c}) == 1}; answer = {'yes' if vis_a else 'no'}; "
      f"matches stored answer: {('yes' if vis_a else 'no') == it['answer']}")
