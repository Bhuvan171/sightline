# SightLine — can AI spot early forest fires from the air?

**Innodata AI Hackathon 2026 · Track 2 (Visual Problem & Model Evaluation)**

SightLine is an automated task factory and visual benchmark for **early-stage aerial forest fire detection and localization**. Real 8 cm/px aerial orthophotos of Dutch woodland (`configs/sar.yaml`) have small, physically grounded fires composited in — **active** flames or **smoldering** burn spots with smoke drifting downwind — alongside look-alike decoys (**mist** wisps, **orange autumn foliage**, and **dark clearings**). Every fire's exact ignition-core coordinate is known by construction before any vision-language model sees the image.

> Interactive leaderboard, knob breakdowns & map inspector: `site/index.html` (built by `make report`).

## Why it matters

Autonomous fire-watch drones and emergency teams rely on vision models to detect early woodland ignitions from overhead imagery before a fire crowns out of control. Two asymmetric failures matter in operations:
- **Missed ignition (false negative):** failing to spot a smoldering spot or canopy-occluded burn allows a small ignition to grow into a major wildfire.
- **False alarm (false positive):** mistaking morning mist, autumn tree crowns, or shadowed clearings for smoke/flames wastes firefighting aircraft and ground crews.

## Results (60 scenes, 180 questions)

We evaluated open-weight vision-language models locally with vLLM alongside three non-model baselines across 60 forested scenes (180 items across S1 presence, S2 localization, and S3 counting).

| Model | S2 F1 @±6 | S2 F1 @±10 | S2 recall @±6 | S1 acc | Empty-tile FPR | S3 MAE | Twin pair both right | Cross-task consistency |
|---|---|---|---|---|---|---|---|---|
| qwen3-vl-8b | **54.2** | **56.6** | **64.7** | **80.0** | 50.0 | 1.05 | **28.6** | 73.3 |
| gemma-4-26b-a4b | 42.2 | 42.2 | 43.6 | 43.3 | **6.2** | 0.97 | 0.0 | 58.3 |
| *baseline-majority* | 26.7 | 26.7 | 26.7 | 73.3 | 100.0 | **0.80** | 0.0 | 0.0 |
| *baseline-blob* | 18.4 | 18.4 | 18.1 | 38.3 | 37.5 | 1.20 | 0.0 | 100.0 |
| *baseline-random* | 6.7 | 8.6 | 6.7 | 53.3 | 37.5 | 1.13 | 0.0 | 6.7 |

Rules are in italics. S2 is graded by one-to-one Hungarian matching (`scipy.optimize.linear_sum_assignment`) of predicted to ground-truth ignition coordinates within `±6` (strict) and `±10` (relaxed) grid units; an empty tile answered `"none"` scores 1.0.

### Key findings
1. **Both VLMs beat every rule at locating fires:** S2 F1 at `±6` is **54.2%** for `Qwen3-VL-8B` and **42.2%** for `Gemma-4-26B-A4B`, against **26.7%** for the strongest rule (`baseline-majority`) and **18.4%** for a classical Difference-of-Gaussians anomaly detector (`baseline-blob`, confirming no easy compositing-artifact shortcut).
2. **Models fail in opposite ways:** `Qwen3-VL-8B` is trigger-happy — it detects most fires (**80.0%** on S1) but raises a false alarm on **50.0%** of fire-free tiles and overcounts by ~1. `Gemma-4-26B-A4B` is cautious (**6.2%** false-alarm rate), but misses most fires (**43.3%** on S1).
3. **Smoldering spots and partial canopy occlusion are the main failure modes:**
   - **Active vs. smoldering (S2 F1 @±6):** `75% → 46%` for `Qwen3-VL-8B`; `56% → 17%` for `Gemma-4-26B-A4B`.
   - **Clear vs. partial canopy occlusion (S2 F1 @±6):** `60% → 36%` for `Qwen3-VL-8B`; `51% → 17%` for `Gemma-4-26B-A4B`.
4. **False alarms land directly on the decoys:** **81%** (`Qwen3-VL-8B`) and **100%** (`Gemma-4-26B-A4B`) of hallucinated fires fall within tolerance of mist wisps, autumn foliage, or dark clearings.
5. **Counterfactual twin sensitivity remains weak:** On empty-vs-occupied twin pairs (identical woodland tile and decoys, with 0 vs. 1 fire added), both items are answered right on only **28.6%** of pairs for `Qwen3-VL-8B` and **0.0%** for `Gemma-4-26B-A4B`.

## What is in a task

Every `1024×1024` top-down image carries a crisp `0–100` coordinate grid (`X: 0→100` left to right, `Y: 0→100` top to bottom) and generates three questions:

| Task | Question | Ground truth & grading |
|---|---|---|
| **S1 — Presence** | Are any forest fires (active flames or smoldering burn spots with smoke) visible? Ignore mist, autumn foliage, and dark shadows. | `yes` / `no` (exact match, plus empty-tile false-positive rate) |
| **S2 — Localization** *(core)* | Give the `(x, y)` coordinate of each fire's **ignition core** (where the charred spot / smoke originates, not the downwind smoke tip), or `none`. | `[(x, y), ...]` or `none` (1-to-1 Hungarian matching at `±6` / `±10`) |
| **S3 — Counting** | How many distinct forest fires are visible? | `0–3` (exact accuracy and MAE) |

### Visual difficulty knobs & pipeline checks
- **6 forested PDOK sites** (`vijlenerbos`, `hoge_veluwe`, `veluwezoom`, `utrechtse_heuvelrug`, `amerongse_berg`, `speulderbos`) via 8 cm/px `Actueel_orthoHR` (or custom images via `--local-dir`).
- **6 controlled knobs:** simulated drone altitude (`60m` = `22–32 px`, `100m` = `15–22 px`, `160m` = `10–15 px`), background clutter (`low` / `high` by Sobel gradient), fire stage (`active` / `smoldering`), partial canopy occlusion (`none` / `partial`), atmospheric lighting (`clear` / `dusk_haze`), and fire count (`0–3`).
- **Physically grounded synthesis (`sightline/sar_synth.py`):** multi-octave domain-warped FBM charred burn scar, asymmetric flame tongues / dull embers, partial foliage occlusion, billowing directional smoke plume + ground shadow, local sensor noise matching, and a strict legibility filter (`min_contrast >= 18.0`, `min_core_px >= 10`, `min_sep_u >= 14.0`, `min_edge_margin_u >= 7.0`).
- **Human-auditable QC (`data/sar/images_verify/`):** every scene writes a verification image with green `±6` circles, orange decoy boxes, and 4× zoom crops around each ignition core.

## Reproduce

```bash
# 1. Install
python3 -m venv .venv && .venv/bin/pip install -e .

# 2. Build the 60-scene dataset (180 items across S1/S2/S3; caches 18 PDOK woodland tiles)
make build

# 3. Run unit, parser, Hungarian-matching & mutation tests (17 passed)
make test

# 4. Run baselines & build interactive report -> site/index.html
make report
```

### Evaluate VLMs (vLLM or OpenRouter)
```bash
# Option A: Local GPU vLLM panel (uses scripts/serve.sh + configs/models.yaml)
.venv/bin/python scripts/sar_panel.py --skip-think

# Option B: Any OpenAI-compatible API / OpenRouter
export OPENROUTER_API_KEY="sk-or-..."
.venv/bin/python -m sightline.sar_eval --provider openrouter --model openai/gpt-4o \
    --items data/sar/items.jsonl --out results/sar/gpt-4o.jsonl
make report
```

## Docker

```bash
docker build -t sightline .
docker run --rm sightline
```

Validation logs (`docs/validation/pytest.log`, `docs/validation/sar_build_log.json`, `docs/validation/sar_items_sample.jsonl`) and a walkthrough video script (`docs/demo_script.md`) are included in the repository.

## Data licence & limitations

- **Data licence:** PDOK `Actueel_orthoHR` aerial orthophotos (CC BY 4.0).
- **Limitations:** Fires and decoys are synthetic RGB composites over real aerial orthophotos (no thermal IR band). Only two open-weight VLMs (`Qwen3-VL-8B` and `Gemma-4-26B-A4B`) were scored across 60 scenes (20 scenes per altitude tier), so altitude-tier trends are exploratory. No human baseline was collected.
