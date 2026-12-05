import numpy as np
import pandas as pd

from sightline.metrics import bootstrap_ci, consistency_metrics, ego_metrics, twin_metrics


def _df(rows):
    base = dict(qtype="T1", variant="oblique", probe=None, probe_group=None, main=True, model="m")
    return pd.DataFrame([dict(base, **r) for r in rows])


def test_bootstrap_ci_contains_mean():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(dict(correct=rng.random(400) < 0.7, scene_id=np.repeat(np.arange(100), 4)))
    m, lo, hi = bootstrap_ci(df)
    assert lo <= m <= hi and abs(m - df.correct.mean()) < 1e-9 and hi - lo < 0.2


def test_ego_rate_all_camera():
    rows = []
    for i, (dv, cv) in enumerate([(True, True), (True, False), (False, True), (False, False)] * 10):
        cam = "yes" if cv else "no"
        rows.append(dict(id=str(i), scene_id=str(i), answer="yes" if dv else "no", cam_vis=cv, pred=cam,
                         correct=cam == ("yes" if dv else "no")))
    e = ego_metrics(_df(rows))
    assert e["camera_follow_rate"] == 1.0
    assert e["acc_agree"] == 1.0 and e["acc_conflict"] == 0.0 and e["n_conflict"] == 20


def test_twin_both_correct():
    rows = [dict(id="a", scene_id="s", probe="twin_alt", probe_group="g1", answer="no", pred="no", correct=True),
            dict(id="b", scene_id="s", probe="twin_alt", probe_group="g1", answer="yes", pred="no", correct=False),
            dict(id="c", scene_id="t", probe="twin_alt", probe_group="g2", answer="no", pred="no", correct=True),
            dict(id="d", scene_id="t", probe="twin_alt", probe_group="g2", answer="yes", pred="yes", correct=True)]
    t = twin_metrics(_df(rows))
    assert t["pair_acc"] == 0.5 and t["flip_rate"] == 0.5 and t["n_pairs"] == 2


def test_consistency_counts_violation():
    rows = [dict(id=f"l{a}", scene_id="s", probe="ladder", probe_group="L", agl=a, answer="yes", pred=p,
                 correct=p == "yes") for a, p in [(30, "no"), (60, "yes"), (90, "no"), (120, "yes")]]
    rows += [dict(id="base", scene_id="s", answer="yes", pred="yes", correct=True),
             dict(id="sym", scene_id="s", probe="sym", probe_group="base", answer="yes", pred="no", correct=False)]
    c = consistency_metrics(_df(rows))
    assert c["ladder_violation_rate"] == 1.0 and c["n_ladders"] == 1
    assert c["sym_mismatch_rate"] == 1.0 and c["n_sym"] == 1


def test_always_yes_is_not_egocentric():
    """Camera-visible targets far outnumber hidden ones; an always-'yes' model must show no camera reliance."""
    rows = []
    for i, (dv, cv, n) in enumerate([(True, True, 40), (False, True, 40), (True, False, 5), (False, False, 5)]):
        for j in range(n):
            rows.append(dict(id=f"{i}-{j}", scene_id=f"{i}-{j}", answer="yes" if dv else "no", cam_vis=cv,
                             pred="yes", correct=dv))
    e = ego_metrics(_df(rows))
    assert abs(e["acc_agree"] - 0.5) < 1e-9 and abs(e["acc_conflict"] - 0.5) < 1e-9
    assert abs(e["camera_reliance"]) < 1e-9 and abs(e["skill"]) < 1e-9 and e["yes_rate"] == 1.0
