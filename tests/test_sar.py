"""Unit, property, mutation, and end-to-end smoke tests for SightLine Forest-Fire SAR."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from sightline.sar_build import build_sar_dataset
from sightline.sar_metrics import grade_item, match_points, parse_sar_answer, run_sar_baselines, summarize_model
from sightline.sar_report import build_sar_report
from sightline.sar_synth import composite_distractor, composite_fire, map_to_px, px_to_map


def test_coord_roundtrip():
    for x, y in [(0.0, 0.0), (50.0, 50.0), (34.2, 71.8), (100.0, 100.0)]:
        px, py = map_to_px(x, y, image_size=1024, border_px=40)
        rx, ry = px_to_map(px, py, image_size=1024, border_px=40)
        assert abs(rx - x) < 1e-6 and abs(ry - y) < 1e-6


@pytest.mark.parametrize("stage", ["active", "smoldering"])
def test_composite_fire_contrast_and_bounds(stage: str):
    rng = np.random.default_rng(7)
    canvas = np.full((944, 944, 3), (42, 68, 38), dtype=np.uint8)
    contrast = composite_fire(
        canvas,
        cx_px=450.0,
        cy_px=450.0,
        core_px=20,
        stage=stage,
        wind_deg=60.0,
        occlude_partial=False,
        rng=rng,
    )
    assert contrast > 18.0
    # Plume extends downwind (northeast for wind_deg=60)
    plume_patch = canvas[390:440, 460:515].astype(float)
    bg_patch = canvas[100:150, 100:150].astype(float)
    assert float(plume_patch.mean() - bg_patch.mean()) > 8.0
    # Out-of-bounds placement rejected cleanly
    assert composite_fire(canvas, 5.0, 5.0, 20, stage, 60.0, False, rng) == 0.0


@pytest.mark.parametrize("kind", ["mist", "autumn_patch", "dark_clearing"])
def test_composite_distractors(kind: str):
    rng = np.random.default_rng(13)
    base = np.full((944, 944, 3), (48, 74, 42), dtype=np.uint8)
    canvas = base.copy()
    composite_distractor(canvas, 400.0, 400.0, 18, kind, wind_deg=120.0, rng=rng)
    diff = np.abs(canvas[350:450, 350:450].astype(float) - base[350:450, 350:450].astype(float)).mean()
    assert diff > 2.0


@pytest.mark.parametrize(
    "qtype,raw,expected",
    [
        ("S1", "Smoke plume rising from dark burn scar.\nAnswer: yes", "yes"),
        ("S1", "<think>checking mist</think>\nOnly morning mist, no burn scar.\n**Answer:** No.", "no"),
        ("S1", "Unclear response without answer line", None),
        ("S2", "Two active ignitions.\nAnswer: (34, 72), (81.5, 19)", [[34.0, 72.0], [81.5, 19.0]]),
        ("S2", "Only autumn foliage.\nAnswer: none", []),
        ("S2", "<think>...</think>\nAnswer: [12, 88]", [[12.0, 88.0]]),
        ("S2", "Answer: (150, 200)", None),
        ("S3", "Counted carefully.\nAnswer: 3", 3),
        ("S3", "Answer: none", 0),
    ],
)
def test_parse_sar_answer(qtype, raw, expected):
    assert parse_sar_answer(qtype, raw) == expected


def test_hungarian_matching_and_mutations():
    truth = [[25.0, 40.0], [70.0, 65.0]]
    distractors = [[50.0, 50.0]]

    m_ok = match_points([[72.0, 62.0], [28.0, 41.0]], truth, tol=6.0, distractors=distractors)
    assert m_ok["exact_match"] is True
    assert m_ok["f1"] == 1.0 and m_ok["tp"] == 2 and m_ok["fp"] == 0

    # Mutation 1: shifted point outside tolerance (>6.0) drops recall & exact_match
    m_shift = match_points([[25.0, 40.0], [80.0, 65.0]], truth, tol=6.0, distractors=distractors)
    assert m_shift["exact_match"] is False
    assert m_shift["tp"] == 1 and m_shift["fp"] == 1 and m_shift["fn"] == 1
    assert m_shift["f1"] == 0.5

    # Mutation 2: duplicate prediction near the same GT fire yields 1 TP + 1 FP (1-to-1)
    m_dup = match_points([[25.0, 40.0], [26.0, 41.0]], truth, tol=6.0)
    assert m_dup["tp"] == 1 and m_dup["fp"] == 1 and m_dup["fn"] == 1

    # Mutation 3: hallucinated prediction on distractor (mist/autumn) triggers false_alarm & distractor_fp
    m_fa = match_points([[51.0, 49.0]], [], tol=6.0, distractors=distractors)
    assert m_fa["false_alarm"] is True and m_fa["distractor_fp"] == 1 and m_fa["f1"] == 0.0

    m_empty = match_points([], [], tol=6.0)
    assert m_empty["exact_match"] is True and m_empty["f1"] == 1.0


def test_end_to_end_fire_build_baselines_and_report(tmp_path: Path):
    local_dir = tmp_path / "forest_tiles"
    local_dir.mkdir()
    rng = np.random.default_rng(11)
    for i in range(4):
        yy, xx = np.mgrid[0:944, 0:944]
        bg = np.zeros((944, 944, 3), dtype=np.float32)
        bg[..., 0] = 44 + 12 * np.sin(xx / 25.0 + i)
        bg[..., 1] = 70 + 16 * np.cos(yy / 28.0 + i)
        bg[..., 2] = 38 + 8 * np.sin((xx + yy) / 40.0)
        bg += rng.normal(0, 9.0, size=bg.shape)
        Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)).save(local_dir / f"forest_{i}.jpg")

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

    items = [json.loads(l) for l in open(data_dir / "items.jsonl")]
    items_by_id = {it["id"]: it for it in items}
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
    assert set(summary["breakdowns"]["fire_stage"]).issubset({"active", "smoldering"})

    out_html = tmp_path / "site" / "index.html"
    build_sar_report(data_dir, res_dir, out_html)
    assert out_html.exists()
    assert "Aerial Forest Fire Detection" in out_html.read_text()
