from sightline.briefs import brief_ok, parse_readback


def test_readback_must_match_facts():
    item = dict(target="B", knobs=dict(agl=62.4))
    good = parse_readback('{"target_label": "B", "drone_altitude_m": 62, "hints_answer": false}')
    assert brief_ok(item, good, "At 02:10 the drone hovers 62 m up. Can it see team B at the bridge?")
    assert not brief_ok(item, dict(good, target_label="C"), "...")
    assert not brief_ok(item, dict(good, drone_altitude_m=80), "...")
    assert not brief_ok(item, dict(good, hints_answer=True), "...")


def test_leak_words_rejected():
    item = dict(target="B", knobs=dict(agl=62.0))
    rb = dict(target_label="B", drone_altitude_m=62, hints_answer=False)
    assert not brief_ok(item, rb, "Team B is hidden behind the ridge; can the drone at 62 m see them?")
    assert not brief_ok(item, rb, "The view to B is blocked. Can the drone see B?")


def test_parse_readback_tolerates_fences():
    assert parse_readback('```json\n{"target_label": "A", "drone_altitude_m": 40, "hints_answer": false}\n```')["target_label"] == "A"
    assert parse_readback("no json here") is None
