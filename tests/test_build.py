import numpy as np
import pytest

from sightline.validate import check_legibility, select_balanced


def _item(i, theta, tier, dv, cv):
    return dict(id=f"i{i}", qtype="T1", variant="oblique", probe=None, answer="yes" if dv else "no",
                knobs=dict(theta=theta, margin_tier=tier, cam_vis=cv))


def _pool(counts):
    """counts: {(theta, tier, dv, cv): n}"""
    out, i = [], 0
    for (th, tier, dv, cv), n in counts.items():
        for _ in range(n):
            out.append(_item(i, th, tier, dv, cv))
            i += 1
    return out


BINS = [[0, 45], [45, 90], [90, 135], [135, 180]]


def test_balance_equal_cells():
    """Within each cell and each camera-visibility value, yes and no are equal: the camera's answer is then
    independent of the true answer (copying the camera scores exactly 50%)."""
    rng = np.random.default_rng(0)
    pool = _pool({(10, "easy", True, True): 9, (10, "easy", True, False): 3, (10, "easy", False, True): 5,
                  (10, "easy", False, False): 7, (100, "hard", True, True): 4, (100, "hard", True, False): 6,
                  (100, "hard", False, True): 8, (100, "hard", False, False): 2})
    sel, report = select_balanced(pool, BINS, rng)
    cells = {}
    for it in sel:
        k = (it["knobs"]["theta"], it["knobs"]["margin_tier"], it["answer"], it["knobs"]["cam_vis"])
        cells[k] = cells.get(k, 0) + 1
    assert cells[(10, "easy", "yes", True)] == cells[(10, "easy", "no", True)] == 5
    assert cells[(10, "easy", "yes", False)] == cells[(10, "easy", "no", False)] == 3
    assert cells[(100, "hard", "yes", True)] == cells[(100, "hard", "no", True)] == 4
    assert cells[(100, "hard", "yes", False)] == cells[(100, "hard", "no", False)] == 2
    cam_right = np.mean([(it["answer"] == "yes") == it["knobs"]["cam_vis"] for it in sel])
    assert cam_right == 0.5
    assert report["0-45/easy"] == 8


def test_balance_reports_shortfall():
    rng = np.random.default_rng(0)
    pool = _pool({(10, "easy", True, True): 9, (10, "easy", True, False): 1, (10, "easy", False, True): 5,
                  (10, "easy", False, False): 7})
    with pytest.raises(ValueError, match="0-45/easy"):
        select_balanced(pool, BINS, rng, min_per_cell=12, strict=True)


def test_legibility_overlap():
    assert check_legibility([(10, 10, 40, 40), (100, 100, 130, 130)], 1024, 768)
    assert not check_legibility([(10, 10, 40, 40), (30, 30, 60, 60)], 1024, 768)
    assert not check_legibility([(1000, 10, 1030, 40)], 1024, 768)


def test_balance_kills_distance_shortcut():
    """Near targets mostly visible in the pool; after balancing, 'near => yes' is at chance."""
    rng = np.random.default_rng(1)
    pool = []
    for i in range(800):
        near = i % 2 == 0
        dv = rng.random() < (0.8 if near else 0.3)
        cv = bool(rng.random() < 0.5)
        it = _item(i, 100, "easy", dv, cv)
        it["knobs"]["dist"] = 300.0 if near else 900.0
        pool.append(it)
    sel, _ = select_balanced(pool, BINS, rng, by_tier=False, dist_split=True)
    near_yes = np.mean([it["answer"] == "yes" for it in sel if it["knobs"]["dist"] < 600])
    far_yes = np.mean([it["answer"] == "yes" for it in sel if it["knobs"]["dist"] >= 600])
    assert near_yes == 0.5 and far_yes == 0.5


def test_cap_classes_reduces_majority():
    from sightline.validate import cap_classes
    rng = np.random.default_rng(0)
    pool = [dict(id=str(i), answer=a) for i, a in enumerate(["30 m"] * 50 + ["60 m"] * 20 + ["90 m"] * 10 + ["none"] * 5)]
    sel = cap_classes(pool, rng)
    counts = {a: sum(it["answer"] == a for it in sel) for a in ("30 m", "60 m", "90 m", "none")}
    assert counts == {"30 m": 15, "60 m": 15, "90 m": 10, "none": 5}


def test_balance_yes_no_within_distance():
    from sightline.validate import balance_yes_no
    rng = np.random.default_rng(2)
    pool = []
    for i in range(400):
        near = i % 2 == 0
        pool.append(dict(id=str(i), answer="yes" if rng.random() < (0.8 if near else 0.2) else "no",
                         knobs=dict(dist=300.0 if near else 900.0)))
    sel = balance_yes_no(pool, rng, by_dist=True)
    for near in (True, False):
        sub = [it for it in sel if (it["knobs"]["dist"] < 600) == near]
        assert np.mean([it["answer"] == "yes" for it in sub]) == 0.5
