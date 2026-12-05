import re

import numpy as np
import pytest

from sightline.items import make_items, text_profile_answer
from tests.test_scene import CFG, RC, world  # noqa: F401  (fixture)
from sightline.scene import label_scene, sample_scene

ICFG = dict(CFG, margins=dict(min=5.0, hard=[5, 15], medium=[15, 40], easy=[40, 10000]), twin_delta_m=12.0,
            ladder_heights=[30, 60, 90, 120], ladder_frac=1.0, agl_range=[20, 130])


@pytest.fixture(scope="module")
def labelled(world):  # noqa: F811
    p, masks, caster, renderer = world
    rng = np.random.default_rng(5)
    scenes = []
    while len(scenes) < 8:
        s = sample_scene(p, masks, rng, CFG, RC, (90, 180))
        if s is None:
            continue
        s = label_scene(s, p, caster, renderer, ICFG)
        if s["valid"]:
            s["scene_id"] = f"syn{len(scenes)}"
            scenes.append(s)
    return p, scenes


def _all_items(labelled):
    p, scenes = labelled
    rng = np.random.default_rng(0)
    return [it for s in scenes for it in make_items(s, p, ICFG, rng, verify=None)]


def test_t1_answer_matches_solver(labelled):
    p, scenes = labelled
    by_id = {s["scene_id"]: s for s in scenes}
    n = 0
    for it in _all_items(labelled):
        if it["qtype"] == "T1" and it["probe"] is None:
            t = next(t for t in by_id[it["scene_id"]]["targets"] if t["label"] == it["target"])
            assert it["answer"] == ("yes" if t["drone_vis"] else "no")
            n += 1
    assert n > 10


def test_twin_flips(labelled):
    items = [it for it in _all_items(labelled) if it["probe"] == "twin_alt"]
    assert items
    groups = {}
    for it in items:
        groups.setdefault(it["probe_group"], []).append(it)
    for g in groups.values():
        assert len(g) == 2
        a, b = sorted(g, key=lambda it: it["knobs"]["agl"])
        assert (a["answer"], b["answer"]) == ("no", "yes")
        assert a["target"] == b["target"] and a["scene_id"] == b["scene_id"]
        assert re.sub(r"\d+ m above", "", a["question"]) == re.sub(r"\d+ m above", "", b["question"])


def test_ladder_monotone(labelled):
    groups = {}
    for it in _all_items(labelled):
        if it["probe"] == "ladder":
            groups.setdefault(it["probe_group"], []).append(it)
    assert groups
    for g in groups.values():
        ans = [it["answer"] for it in sorted(g, key=lambda it: it["knobs"]["agl"])]
        assert ans == sorted(ans, key=lambda a: a == "yes")      # all "no" before any "yes"


def test_no_answer_leak(labelled):
    p, scenes = labelled
    for it in _all_items(labelled):
        q = it["question"].lower()
        for word in ("visible", "blocked", "hidden", "obstructed"):
            assert word not in q
        t = next((t for s in scenes for t in s["targets"]
                  if s["scene_id"] == it["scene_id"] and t["label"] == it.get("target")), None)
        if t is not None and it["variant"] != "text":
            assert f"{t['h_star']:.1f}" not in q and f"{t['margin']:.1f}" not in q


def test_t2_exact_set(labelled):
    p, scenes = labelled
    by_id = {s["scene_id"]: s for s in scenes}
    n = 0
    for it in _all_items(labelled):
        if it["qtype"] == "T2":
            vis = sorted(t["label"] for t in by_id[it["scene_id"]]["targets"] if t["drone_vis"])
            assert it["answer"] == (", ".join(vis) if vis else "none")
            n += 1
    assert n > 0


def test_text_items_supported_by_table(labelled):
    for it in _all_items(labelled):
        if it["variant"] == "text":
            assert text_profile_answer(it["profile"], it["drone_z"], it["target_z"]) == it["answer"]


def test_t4_uses_configured_heights(labelled):
    p, scenes = labelled
    cfg = dict(ICFG, ladder_heights=[20, 40, 70, 110])
    rng = np.random.default_rng(3)
    t4 = [it for s in scenes for it in make_items(s, p, cfg, rng) if it["qtype"] == "T4"]
    assert t4
    for it in t4:
        assert "20 m, 40 m, 70 m or 110 m" in it["question"]
        assert it["choices"] == ["20 m", "40 m", "70 m", "110 m", "none"] and it["answer"] in it["choices"]


def test_probes_legible_at_their_heights(world):  # noqa: F811
    """T4 heights and twin heights each leave a visible gap at the deciding point."""
    from sightline.render import Cam
    from sightline.scene import evidence
    from tests.test_scene import LEG
    p, masks, caster, renderer = world
    cfg = dict(ICFG, legible=LEG)
    rng = np.random.default_rng(7)
    n_t4 = n_tw = 0
    for _ in range(400):
        s = sample_scene(p, masks, rng, cfg, dict(RC, legible=LEG), (45, 180))
        if s is None:
            continue
        s = label_scene(s, p, caster, renderer, cfg)
        if not s["valid"] or not any(t["ok"] for t in s["targets"]):
            continue
        s["scene_id"] = "leg"
        cam = Cam(**s["camera"]["cam"])
        dg = np.array(s["drone"]["ground"])
        tg = {t["label"]: t for t in s["targets"]}
        for it in make_items(s, p, cfg, rng, verify=None):
            t = tg.get(it["target"])
            if it["qtype"] == "T4":
                for c in it["choices"][:-1]:
                    a = float(c.split()[0])
                    gm, gp = evidence(cam, t["eye"], dg[:2], dg[2] + a, dg[2] + t["h_star"], t["block_frac"])
                    assert abs(gm) >= LEG["gap_m"] and gp >= LEG["gap_px"]
                n_t4 += 1
            if it["probe"] == "twin_alt":
                gm, gp = evidence(cam, t["eye"], dg[:2], dg[2] + it["knobs"]["agl"], dg[2] + t["h_star"],
                                  t["block_frac"])
                assert abs(gm) >= LEG["gap_m"] - 1e-6 and gp >= LEG["gap_px"] - 1e-6
                assert (gm > 0) == (it["answer"] == "yes")
                n_tw += 1
        if n_t4 >= 3 and n_tw >= 4:
            break
    assert n_t4 >= 3 and n_tw >= 4
