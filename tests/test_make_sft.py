import json

from finetune.make_sft import make_records, reason_text

SCENE = dict(scene_id="train-69BZ2_0-00001", patch="69BZ2_0", drone=dict(agl=60.0), targets=[
    dict(label="A", h_star=85.2, block_frac=0.61, block_type="trees", drone_vis=False),
    dict(label="B", h_star=-40.0, block_frac=0.2, block_type="terrain", drone_vis=True),
    dict(label="C", h_star=22.0, block_frac=0.45, block_type="building", drone_vis=True),
    dict(label="D", h_star=140.0, block_frac=0.3, block_type="terrain", drone_vis=False)])


def _item(qtype, target, answer, agl=60.0, **kw):
    return dict(id=f"x-{qtype}-{target}-{agl}", scene_id=SCENE["scene_id"], patch=SCENE["patch"], qtype=qtype,
                target=target, answer=answer, question="Q", image="img.jpg", variant="oblique", probe=None,
                knobs=dict(agl=agl), split="train", **kw)


def test_reason_matches_answer():
    for t in SCENE["targets"]:
        for agl in (30.0, 60.0, 100.0, 150.0):
            ans = "yes" if agl > t["h_star"] else "no"
            r = reason_text(_item("T1", t["label"], ans, agl), SCENE)
            assert r.endswith(f"Answer: {ans}")
            assert ("line is clear" in r) == (ans == "yes")


def test_t2_and_t4_reasons_end_with_answer():
    r2 = reason_text(_item("T2", None, "B, C"), SCENE)
    assert r2.endswith("Answer: B, C") and "A:" in r2 and "D:" in r2
    r4 = reason_text(_item("T4", "A", "90 m", choices=["30 m", "60 m", "90 m", "120 m", "none"]), SCENE)
    assert r4.endswith("Answer: 90 m") and "85 m" in r4


def test_no_test_tiles(tmp_path):
    items = [_item("T1", "A", "no"), dict(_item("T1", "B", "yes"), patch="69GN1_0", split="nl_test")]
    p_items, p_scenes = tmp_path / "items.jsonl", tmp_path / "scenes.jsonl"
    p_items.write_text("\n".join(json.dumps(i) for i in items) + "\n")
    p_scenes.write_text(json.dumps(SCENE) + "\n")
    recs = make_records(p_items, p_scenes, test_tiles=["69GN1", "69GN2"])
    assert len(recs) == 1 and "69GN1" not in json.dumps(recs)
    m = recs[0]["messages"]
    assert m[0]["role"] == "user" and m[1]["role"] == "assistant" and m[1]["content"].endswith("Answer: no")


def test_tiny_critical_height_reads_naturally():
    scene = dict(SCENE, targets=[dict(label="A", h_star=1.3, block_frac=0.9, block_type="terrain", drone_vis=True)])
    r = reason_text(_item("T1", "A", "yes", 55.0), scene)
    assert "about 0 m" not in r and "line is clear" in r
