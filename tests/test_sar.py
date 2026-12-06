"""Unit, property, mutation, and end-to-end smoke tests for SightLine SAR."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from sightline.sar_build import build_sar_dataset
from sightline.sar_metrics import grade_item, match_points, parse_sar_answer, run_sar_baselines, summarize_model
from sightline.sar_report import build_sar_report
from sightline.sar_synth import composite_sprite, map_to_px, px_to_map, render_person_sprite


def test_coord_roundtrip():
    for x, y in [(0.0, 0.0), (50.0, 50.0), (34.2, 71.8), (100.0, 100.0)]:
        px, py = map_to_px(x, y, image_size=1024, border_px=40)
        rx, ry = px_to_map(px, py, image_size=1024, border_px=40)
        assert abs(rx - x) < 1e-6 and abs(ry - y) < 1e-6


def test_sprite_muted_natural_colors():
    rng = np.random.default_rng(7)
    for pose in ("standing", "walking", "lying", "waving"):
        spr = render_person_sprite(22, pose, 35.0, rng)
        arr = np.asarray(spr)
        mask = arr[..., 3] > 20
        assert mask.any()
        rgb = arr[mask, :3].astype(float)
        # Ensure no bright neon marker colors (channel saturation remains muted)
        sat = rgb.max(axis=1) - rgb.min(axis=1)
        assert float(sat.mean()) < 65.0


def test_composite_bounds_and_contrast():
    rng = np.random.default_rng(3)
    canvas = np.full((944, 944, 3), (120, 140, 105), dtype=np.uint8)
    spr = render_person_sprite(20, "standing", 15.0, rng)
    contrast = composite_sprite(canvas, spr, 450.0, 450.0, sun_az_deg=140.0, occlude_partial=False, rng=rng)
    assert contrast > 8.0
    # Out-of-bounds sprite placement is rejected cleanly
    assert composite_sprite(canvas, spr, 4.0, 4.0, sun_az_deg=140.0, occlude_partial=False, rng=rng) == 0.0


@pytest.mark.parametrize(
    "qtype,raw,expected",
    [
        ("S1", "I see a person near the path.\nAnswer: yes", "yes"),
        ("S1", "<think>checking rocks</think>\nOnly rocks.\n**Answer:** No.", "no"),
        ("S1", "Unclear response without answer line", None),
        ("S2", "Found two people.\nAnswer: (34, 72), (81.5, 19)", [[34.0, 72.0], [81.5, 19.0]]),
        ("S2", "No survivors visible.\nAnswer: none", []),
        ("S2", "<think>...</think>\nAnswer: [12, 88]", [[12.0, 88.0]]),
        ("S2", "Answer: (150, 200)", None),  # out of 0..100 range
        ("S3", "Counted carefully.\nAnswer: 3", 3),
        ("S3", "Answer: none", 0),
    ],
)
def test_parse_sar_answer(qtype, raw, expected):
    assert parse_sar_answer(qtype, raw) == expected


def test_hungarian_matching_and_mutations():
    truth = [[25.0, 40.0], [70.0, 65.0]]
    distractors = [[50.0, 50.0]]

    # Exact / within strict tolerance (6.0)
    m_ok = match_points([[72.0, 62.0], [28.0, 41.0]], truth, tol=6.0, distractors=distractors)
    assert m_ok["exact_match"] is True
    assert m_ok["f1"] == 1.0 and m_ok["tp"] == 2 and m_ok["fp"] == 0

    # Mutation 1: shifted point outside tolerance (>6.0) must drop recall & exact_match
    m_shift = match_points([[25.0, 40.0], [80.0, 65.0]], truth, tol=6.0, distractors=distractors)
    assert m_shift["exact_match"] is False
    assert m_shift["tp"] == 1 and m_shift["fp"] == 1 and m_shift["fn"] == 1
    assert m_shift["f1"] == 0.5

    # Mutation 2: duplicate prediction near the same GT target must yield 1 TP + 1 FP (1-to-1)
    m_dup = match_points([[25.0, 40.0], [26.0, 41.0]], truth, tol=6.0)
    assert m_dup["tp"] == 1 and m_dup["fp"] == 1 and m_dup["fn"] == 1

    # Mutation 3: hallucinated prediction on distractor on empty tile triggers false_alarm & distractor_fp
    m_fa = match_points([[51.0, 49.0]], [], tol=6.0, distractors=distractors)
    assert m_fa["false_alarm"] is True and m_fa["distractor_fp"] == 1 and m_fa["f1"] == 0.0

    # Empty-empty match is perfect
    m_empty = match_points([], [], tol=6.0)
    assert m_empty["exact_match"] is True and m_empty["f1"] == 1.0


def test_end_to_end_sar_build_baselines_and_report(tmp_path: Path):
    # Create offline local landscape tiles
    local_dir = tmp_path / "raw_tiles"
    local_dir.mkdir()
    rng = np.random.default_rng(11)
    for i in range(4):
        yy, xx = np.mgrid[0:944, 0:944]
        bg = np.zeros((944, 944, 3), dtype=np.float32)
        bg[..., 0] = 95 + 18 * np.sin(xx / 45.0 + i)
        bg[..., 1] = 115 + 20 * np.cos(yy / 50.0 + i)
        bg[..., 2] = 75 + 10 * np.sin((xx + yy) / 70.0)
        bg += rng.normal(0, 8.0, size=bg.shape)
        Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)).save(local_dir / f"meadow_{i}.jpg")

    cfg = yaml.safe_load(Path("configs/sar.yaml").read_text())
    data_dir = tmp_path / "sar_data"
    log = build_sar_dataset(cfg, data_dir, n_scenes=8, local_dir=local_dir, seed=99)
    assert log["n_scenes"] == 8
    assert log["n_items"] == 24
    assert (data_dir / "items.jsonl").exists()
    assert (data_dir / "scenes.jsonl").exists()
    assert len(list((data_dir / "images").glob("*.jpg"))) == 8
    assert len(list((data_dir / "images_verify").glob("*_gt.jpg"))) == 8

    res_dir = tmp_path / "results"
    paths = run_sar_baselines(data_dir / "items.jsonl", res_dir, data_dir=data_dir, seed=0)
    assert len(paths) == 3

    # Verify summarize_model & grade_item work end-to-end
    import json
    items = [json.loads(l) for l in open(data_dir / "items.jsonl")]
    items_by_id = {it["id"]: it for it in items}
    # Construct a perfect oracle run to test consistency & twin metrics
    oracle_rows = []
    for it in items:
        g = grade_item(it, it["answer"])
        oracle_rows.append(dict(id=it["id"], model="oracle", raw="", pred=it["answer"], correct=g["correct"], grade=g))
    summary = summarize_model(items_by_id, oracle_rows)
    assert summary["s1_acc"] == 1.0
    assert summary["s2_f1_strict"] == 1.0
    assert summary["s3_acc"] == 1.0
    assert summary["cross_task_consistency"] == 1.0
    assert summary["s2_twin_both_ok"] == 1.0

    out_html = tmp_path / "site" / "sar.html"
    build_sar_report(data_dir, res_dir, out_html)
    assert out_html.exists()
    assert "Interactive Map Inspector" in out_html.read_text()
