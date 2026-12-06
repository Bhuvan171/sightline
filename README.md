# SightLine — can AI spot early forest fires from the air?

**Innodata AI Hackathon 2026 · Track 2 (Visual Problem & Model Evaluation)**

SightLine is an automated task factory and visual benchmark for **early-stage aerial forest fire detection and localization**. Real 8 cm/px aerial orthophotos of Dutch woodland (`configs/sar.yaml`) have small, physically grounded fires composited in — **active** flames or **smoldering** burn spots with smoke drifting downwind — alongside look-alike decoys (**mist** wisps, **orange autumn foliage**, and **dark clearings**). Every fire's exact ignition-core coordinate is known by construction before any vision-language model sees the image.

> Interactive leaderboard, knob breakdowns & map inspector: `site/index.html` (built by `make report`).

## Why it matters

Autonomous fire-watch drones and emergency teams rely on vision models to detect early woodland ignitions from overhead imagery before a fire crowns out of control. Two asymmetric failures matter in operations:
- **Missed ignition (false negative):** failing to spot a smoldering spot or canopy-occluded burn allows a small ignition to grow into a major wildfire.
- **False alarm (false positive):** mistaking morning mist, autumn tree crowns, or shadowed clearings for smoke/flames wastes firefighting aircraft and ground crews.

## Results (60 scenes, 180 questions; 30 with fire, 30 without)

We evaluated open-weight vision-language models locally with vLLM alongside three non-model baselines across 60 balanced forested scenes (30 with fire, 30 fire-free; 180 items across S1 presence, S2 localization, and S3 counting).

**Can the model find the fires?** On the 30 tiles that really have fire (49 fires), the share each model finds.
False alarms are not counted here; they are in the full leaderboard below (`scripts/sar_detection.py`).

| Model | Fire tiles flagged (S1) | Fires located @±6 | Fires located @±10 | Active @±10 | Smoldering @±10 |
|---|---|---|---|---|---|
| qwen3-vl-8b | 80.0 | 53.1 | 63.3 | 73.1 | 52.2 |
| gemma-4-26b-a4b | 23.3 | 38.8 | 38.8 | 65.4 | 8.7 |
| *baseline-random* | 53.3 | 4.1 | 8.2 | 0.0 | 17.4 |
| kimi-vl-a3b | 46.7 | 0.0 | 8.2 | 7.7 | 8.7 |
| *baseline-blob* | 33.3 | 0.0 | 2.0 | 0.0 | 4.3 |
| *baseline-majority* | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

**Qwen3-VL-8B flags 80% of fire tiles and locates 63.3% of fires within ±10, well ahead of Gemma-4-26B (23.3% and
38.8%), Kimi-VL-A3B (46.7% and 8.2%) and the best rule (8.2% located).** Qwen finds 73% of active fires and 52%
of smoldering ones; Gemma finds active fires (65%) but rarely smoldering ones (9%).

**Kimi-VL-A3B knows when there is a fire but not where.** It has the best presence accuracy (70.0%), the fewest
false alarms (6.7%) and the best count (mean error 0.73, vs 0.82 for the best rule), but on 19 of its 60
localization answers it copied the example coordinates from the prompt, `(34, 72), (81, 19)`. Its localization
score measures prompt-copying rather than vision (Qwen did this once, Gemma never).

**Full leaderboard, false alarms included:**

| Model | S2 F1 @±6 | S2 F1 @±10 | S2 recall @±6 | S1 acc | Empty-tile FPR | S3 MAE | Twin pair both right | Cross-task consistency |
|---|---|---|---|---|---|---|---|---|
| *baseline-majority* | 50.0 | 50.0 | 50.0 | 50.0 | 0.0 | 0.82 | 0.0 | 100.0 |
| gemma-4-26b-a4b | 44.3 | 44.3 | 47.2 | 56.7 | 10.0 | 0.93 | 0.0 | 65.0 |
| kimi-vl-a3b | 38.3 | 41.6 | 38.3 | 70.0 | 6.7 | 0.73 | 0.0 | 65.0 |
| qwen3-vl-8b | 33.0 | 37.9 | 38.1 | 65.0 | 50.0 | 1.17 | 28.6 | 56.7 |
| *baseline-blob* | 31.7 | 32.5 | 31.7 | 48.3 | 36.7 | 0.85 | 0.0 | 100.0 |
| *baseline-random* | 19.7 | 21.6 | 19.7 | 56.7 | 40.0 | 1.15 | 0.0 | 6.7 |

Rules are in italics. S2 is graded by one-to-one Hungarian matching (`scipy.optimize.linear_sum_assignment`) of predicted to ground-truth ignition coordinates within `±6` (strict) and `±10` (relaxed) grid units; an empty tile answered `"none"` counts as fully correct, so `"always none"` (`baseline-majority`) scores 50.0%.

### Key findings
1. **Fire and no-fire tiles are balanced 30/30:** No single label wins by default. An earlier unbalanced build had fire on 73% of tiles, which flattered `"yes"`-heavy models; rebalancing to 30/30 exposed the true precision/recall tradeoff.
2. **Presence accuracy is only modestly above chance:** `65.0%` for `Qwen3-VL-8B` and `56.7%` for `Gemma-4-26B-A4B`, against `50.0%` random/majority.
3. **Neither VLM beats answering `"none"` every time on S2 localization:** `44.3%` F1@±6 (`Gemma-4-26B-A4B`) and `33.0%` (`Qwen3-VL-8B`), vs. `50.0%` for `baseline-majority` — false alarms and missed ignitions cost more than correct hits earn. Both still outperform the classical DoG anomaly detector (`baseline-blob`, which scores `0.0%` on active and smoldering fires and `31.7%` overall purely from empty tiles).
4. **They fail in opposite ways:** `Qwen3-VL-8B` is trigger-happy — it raises a false alarm on **50.0%** of fire-free tiles and overcounts (`+1.07` S3 bias). `Gemma-4-26B-A4B` is cautious (**10.0%** false alarms), but misses many real fires (**56.7%** S1).
5. **Smoldering spots and partial canopy occlusion cause steep drops:**
   - **Active vs. smoldering (S2 F1 @±6):** `46.2% → 24.3%` for `Qwen3-VL-8B`; `38.7% → 10.0%` for `Gemma-4-26B-A4B`.
   - **Clear vs. partial canopy occlusion (S2 F1 @±6):** `35.5% → 22.0%` for `Qwen3-VL-8B`; `51.7% → 11.4%` for `Gemma-4-26B-A4B`.
6. **False alarms land directly on the decoys:** **76.5%** (`Qwen3-VL-8B`) and **100.0%** (`Gemma-4-26B-A4B`) of invented fires fall within tolerance of mist wisps, autumn foliage, or dark clearings.
7. **Counterfactual twin sensitivity remains weak:** On empty-vs-occupied twin pairs (identical woodland tile and decoys, with 0 vs. 1 fire added), both items are answered right on only **28.6%** of pairs for `Qwen3-VL-8B` and **0.0%** for `Gemma-4-26B-A4B`.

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

# 2. Build the 60-scene balanced 30/30 dataset (180 items; caches 18 PDOK woodland tiles)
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
