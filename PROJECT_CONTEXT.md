# SightLine — Complete Project Context & Technical Reference

**Project:** SightLine — Automated Aerial Forest-Fire Detection & Localization Benchmark  
**Event:** Innodata AI Hackathon 2026 — **Track 2: Visual Problem & Model Evaluation**  
**Repository:** `https://github.com/Bhuvan171/sightline` (`main`)

---

## 1. Project Identity & Core Motivation

**SightLine** is an automated visual task factory and diagnostic benchmark that measures whether modern vision-language models (VLMs) can **detect, localize, and count early-stage forest fires** from overhead drone-style aerial photography without being fooled by realistic natural look-alikes.

### Why This Problem Matters
Fire-watch drones and autonomous aerial monitoring systems are increasingly paired with multimodal AI to spot woodland ignitions before a surface burn crowns into an uncontrollable wildfire. In real wildfire operations, visual errors carry steep, asymmetric costs:
- **False Negatives (Missed Ignitions):** Failing to detect a small smoldering spot beneath partial tree canopy—or under dusk haze—allows an early ignition to spread unchecked.
- **False Positives (Decoy Confusion):** Mistaking morning mist wisps for smoke plumes, rust-colored autumn foliage for flames, or deep canopy shadows for burn scars dispatches scarce firefighting aircraft and ground crews to empty forest.

### Why Existing Benchmarks Do Not Test This
Standard VLM benchmarks do not isolate this capability:
- **Generic photo VQA (e.g., VQA v2):** Relies on crowdsourced labels over everyday photos rather than exact calibrated spatial coordinates over real overhead orthophotos, and lacks controlled counterfactual traps.
- **Synthetic block-world reasoning (e.g., CLEVR):** Tests compositional logic on clean studio shapes rather than messy, high-clutter natural forest canopies, smoke translucency, and sensor noise.
- **2D document/chart benchmarks (e.g., ChartQA):** Measure OCR and tabular arithmetic rather than open-terrain visual anomaly discrimination.
- **Standard object detection datasets:** Test bounding-box regression on static pre-collected images without paired counterfactual empty-vs-occupied twins, controlled altitude/occlusion/lighting sweeps, or cross-task logical consistency probes.

**SightLine fills that gap:** every image is built programmatically from **real 8 cm/px aerial orthophotos**, paired with **exact ground-truth ignition coordinates**, **controlled physical difficulty knobs**, **hard look-alike wildfire decoys**, and **deterministic bipartite tolerance grading**.

---

## 2. Track 2 Evaluation Criteria Alignment

| Track 2 Criterion (Weight) | How SightLine Satisfies It |
|---|---|
| **Working implementation & repeatability (25%)** | Fully seeded (`--seed 42`), config-driven (`configs/sar.yaml`), single-command Python pipeline (`make build`, `make test`, `make report`), lean `Dockerfile`, and resumable local vLLM / OpenRouter evaluation (`scripts/sar_panel.py`, `sightline/sar_eval.py`). Builds 60 live forested scenes in ~45 s with 0 drops. |
| **Validity & validation evidence (25%)** | Ground truth is exact by construction (placed ignition cores). Strict legibility & spacing gates (`min_contrast >= 18.0`, `min_core_px >= 10`, `min_sep_u >= 14.0`, `min_edge_margin_u >= 7.0`). Human-auditable QC images (`images_verify/`) draw green `±6` circles, orange decoy boxes, and 4× zoom crops around every fire. A classical Difference-of-Gaussians anomaly detector (`baseline-blob`) scores only **18.4% S2 F1@6**, proving models cannot exploit compositing seams. Covered by 17 unit, parser, and mutation tests (`tests/test_sar.py`, `docs/validation/pytest.log`). |
| **Meaningful variation (20%)** | Three distinct task types (**S1** presence, **S2** `(x, y)` coordinate localization, **S3** counting), **7 counterfactual empty-vs-occupied twin pairs**, **cross-task consistency** checks, and **6 controlled visual difficulty knobs** (`altitude_tier`: `60m`/`100m`/`160m`; `clutter_tier`: `low`/`high`; `fire_stage`: `active`/`smoldering`; `occlusion`: `none`/`partial`; `lighting`: `clear`/`dusk_haze`; `n_fires`: `0–3`). |
| **Original approach & engineering judgement (15%)** | Multi-layer domain-warped FBM fire synthesis + matched local sensor noise + explicit look-alike decoys (`mist`, `autumn_patch`, `dark_clearing`); clean empirical isolation of opposite VLM operating regimes (trigger-happy `Qwen3-VL-8B` vs. overly cautious `Gemma-4-26B-A4B`) and exact attribution of false alarms to decoys. |
| **Practical impact & communication (15%)** | Clear wildfire-watch framing, deterministic Hungarian tolerance scoring, standalone interactive HTML leaderboard & SVG Map Inspector (`site/index.html`), and reproducible CLI / Docker workflows. |

---

## 3. End-to-End Pipeline Architecture

```text
1. Aerial Tile Fetch & Clutter Scoring   [sightline/sar_fetch.py]
   └─> Downloads 8 cm/px Actueel_orthoHR tiles (EPSG:28992) across 6 Dutch forests
       via PDOK WMS 1.3.0 (or loads custom images via --local-dir).
   └─> Computes Sobel luminance gradient clutter_score -> splits low / high at median.

2. Physically Grounded Synthesis         [sightline/sar_synth.py + sightline/sar_build.py]
   └─> Places 2–4 wildfire decoys (mist, autumn_patch, dark_clearing) + 0–3 fires.
   └─> Composites 4-layer fires (burn scar + flames/embers + canopy occlusion + smoke plume)
       and enforces min_contrast >= 18.0.
   └─> Applies clear vs. dusk_haze lighting, frames with 0–100 coordinate grid (1024x1024).
   └─> Saves data/sar/images/*.jpg, data/sar/images_verify/*_gt.jpg, scenes.jsonl,
       items.jsonl, and build_log.json.

3. Non-Model Baselines                   [sightline/sar_metrics.py]
   └─> Generates baseline-random, baseline-majority, and baseline-blob (multi-scale DoG).

4. VLM Evaluation (vLLM or OpenRouter)   [sightline/sar_eval.py + scripts/sar_panel.py]
   └─> Sends base64 1024x1024 gridded image + prompt -> parses Answer: ...
       -> grades S1, S2 (Hungarian @ ±6 / ±10), S3 -> results/sar/<model>.jsonl.

5. Aggregation & Interactive Report      [sightline/sar_report.py + scripts/sar_table.py]
   └─> Computes leaderboard, knob breakdowns, twin-pair accuracy, consistency, distractor FPs.
   └─> Builds standalone site/index.html with interactive SVG Map Inspector.
```

### Real Woodland Sources (`configs/sar.yaml`)
The generator fetches 18 tiles (`3` simulated altitudes × `6` forested Dutch sites, CC BY 4.0) from PDOK's `Actueel_orthoHR` WMS service (`EPSG:28992`):
- `vijlenerbos` (`[196200, 309200]`) — mixed broadleaf/conifer hillside forest
- `hoge_veluwe` (`[185000, 455000]`) — dense pine woodland with heath clearings
- `veluwezoom` (`[198500, 449500]`) — rolling forested ridge
- `utrechtse_heuvelrug` (`[153500, 450500]`) — dense mixed woodland
- `amerongse_berg` (`[161500, 445800]`) — high-canopy forest
- `speulderbos` (`[174500, 473500]`) — ancient beech/oak woodland

Each tile is fetched at a real-world ground span matching the simulated drone altitude:
- **`60m`:** `85.0 m` ground span (`22–32 px` ignition core; `~8.3 cm/px`)
- **`100m`:** `140.0 m` ground span (`15–22 px` ignition core; `~14.8 cm/px`)
- **`160m`:** `220.0 m` ground span (`10–15 px` ignition core; `~23.3 cm/px`)

---

## 4. Physically Grounded Synthesis & Anti-Shortcut Design (`sightline/sar_synth.py`)

A major pitfall in synthetic visual benchmarks is producing flat, circular, or overly bright overlays that either look artificial or let simple pixel-thresholding detectors cheat. SightLine solves this with multi-octave domain-warped procedural synthesis and matched noise:

### Multi-Octave Fractal Warping (`_fbm_noise`)
All scars, flame fronts, smoke billows, and decoy contours are modulated by 3-octave 2D Gaussian-filtered fractal noise and **anisotropically domain-warped along the wind vector** (`wind_deg`), producing jagged, asymmetric organic silhouettes instead of circular stamps.

### Four-Layer Forest Fire Composition (`composite_fire`)
1. **Charred Burn Scar:** Darkens the underlying forest floor multiplicatively (`78%` for `active`, `72%` for `smoldering`) with a subtle warm ash tint (`[58, 54, 50]`), preserving real branch and foliage texture underneath.
2. **Incandescent Flame Front / Embers:**
   - **`active`:** Asymmetric ragged flame tongues concentrated along the downwind edge of the scar, shaded from deep orange-red (`#dc4e12`) to amber-yellow (`#ffcb47`), plus a soft warm radial glow cast onto adjacent foliage.
   - **`smoldering`:** Subtle dull ember specks (`[205, 76, 18]`) inside the dark char core with minimal glow—visually subtle and realistic for early-stage ignition.
3. **Partial Canopy Occlusion (`occlusion == "partial"`):** Borrows a jagged, Gaussian-feathered patch of neighboring forest canopy and blends it over ~35% of one side of the burn core/embers *before* rendering the rising smoke plume above the treetops.
4. **Directional Drifting Smoke Plume & Ground Shadow:** A billowing conical plume (`4.2×–5.8× core_px` long, peaking at `alpha = 0.76–0.82`) originates strictly at the ignition core `(cx_px, cy_px)` and drifts downwind, transitioning from warm charcoal-ash grey near the burn source to cooler grey-white downwind, accompanied by an offset multiplicative ground shadow and matched local sensor noise.

### Three Look-Alike Wildfire Decoys (`composite_distractor`)
Each decoy mimics **one** visual cue of a real wildfire while lacking the full physical signature:
- **`mist`:** Translucent, wind-elongated morning fog/cloud wisp (`[224, 230, 236]`, max alpha `0.62`). *Mimics smoke color/texture, but has no dark burn scar, no point origin, and no embers.*
- **`autumn_patch`:** Domain-warped jagged rust/ochre tree crown (`R: 160–188, G: 98–124, B: 46–66`) modulated by local canopy luminance. *Mimics warm orange flame hues, but has no black char and no smoke plume.*
- **`dark_clearing`:** Jagged shadowed clearing or peat pond (`52%` multiplicative darkening). *Mimics charred ground darkness, but has no glow and no smoke.*

### Atmospheric Lighting & Coordinate Grid
- **`dusk_haze` (`apply_lighting`):** Applies a cool blue-slate afternoon/dusk shift (`[0.82, 0.86, 0.96]`) plus soft atmospheric scattering haze.
- **`0–100` Coordinate Grid (`draw_coord_grid`):** Frames the `944×944` aerial tile inside a `40 px` dark border (`1024×1024` total), drawing crisp dual-tone gridlines and numeric ticks every `10` units (`0..100`) on all four margins (`X` left→right, `Y` top→bottom).
- **Exact Bijective Mapping:**
  ```text
  px = 40 + (x_u / 100.0) * 944
  py = 40 + (y_u / 100.0) * 944
  ```

---

## 5. Dataset Composition, Tasks & Prompts

### 60-Scene Build Summary (`data/sar/build_log.json` / `docs/validation/sar_build_log.json`)
- **Total scenes:** `60` (`0` scenes dropped by `min_contrast >= 18.0`; `1` low-contrast placement retried cleanly)
- **Total items:** `180` (`60 × 3` tasks: S1, S2, S3)
- **Total fires placed:** `76` across `44` occupied scenes (`16` empty decoy-only scenes)
- **Total distractors placed:** `181` (`64` `autumn_patch`, `61` `dark_clearing`, `56` `mist`)
- **Counterfactual twin pairs:** `7` pairs (`14` scenes sharing the exact same background tile, wind, lighting, and decoy placements—once with `0` fires and once with `1` fire added)
- **Knob distributions:**
  - `altitude_tier`: `60m: 20`, `100m: 20`, `160m: 20`
  - `clutter_tier`: `low: 30`, `high: 30`
  - `fire_stage`: `active: 18`, `smoldering: 26`, `none (empty): 16`
  - `occlusion`: `none: 45`, `partial: 15`
  - `lighting`: `clear: 43`, `dusk_haze: 17`
  - `n_fires`: `0: 16`, `1: 21`, `2: 14`, `3: 9`
  - `site`: `vijlenerbos: 11`, `hoge_veluwe: 10`, `veluwezoom: 10`, `utrechtse_heuvelrug: 10`, `amerongse_berg: 10`, `speulderbos: 9`

### Exact Prompts Sent to Every VLM (`sightline/sar_eval.py` & `sightline/sar_build.py`)
- **System prompt:**
  > *You are evaluating a top-down aerial drone image for early-stage forest fire detection. Reason concisely in at most 4 short sentences, then end your response with the final answer line in the exact requested format.*
- **User payload:** Base64-encoded `1024×1024` gridded JPEG + one of three prompts:
  - **S1 (Presence):** *"This is a top-down aerial drone image of wooded terrain with a 0-100 coordinate grid (X from 0 left to 100 right; Y from 0 top to 100 bottom). Are any forest fires (active flames or smoldering burn spots with smoke) visible anywhere in the terrain? Ignore low mist/cloud wisps, orange autumn foliage, and dark shadows. Finish with a final line 'Answer: yes' or 'Answer: no'."*
  - **S2 (Ignition-Core Localization — core task):** *"...Locate every forest fire (active flame or smoldering burn core with smoke) and give the (x, y) coordinate of each fire's ignition core (where the charred spot / smoke originates, not the downwind smoke tip) on the 0-100 scale, or none if no fire is present. Ignore mist/clouds, autumn foliage, and dark shadows. Finish with a final line like 'Answer: (34, 72), (81, 19)' or 'Answer: none'."*
  - **S3 (Counting):** *"...How many distinct forest fires (active or smoldering burn spots with smoke) are visible in the terrain? Ignore mist/clouds, autumn foliage, and dark shadows. Finish with a final line like 'Answer: 2' or 'Answer: 0'."*

---

## 6. Grading Math, Diagnostic Metrics & Baselines (`sightline/sar_metrics.py`)

- **Parsing (`parse_sar_answer`):** Strips `</think>` reasoning blocks and markdown formatting, extracts the **last** `Answer: ...` line, and parses `yes`/`no` (`S1`), valid `[0, 100]` `(x, y)` pairs or `none` → `[]` (`S2`), or integer count (`S3`). Unparseable outputs (`None`) count as wrong.
- **1-to-1 Hungarian Bipartite Matching (`match_points`):** Builds the pairwise Euclidean distance matrix between predicted points and ground-truth ignition cores, solves optimal assignment with `scipy.optimize.linear_sum_assignment`, and counts a match as a **True Positive (TP)** iff `distance <= tol`:
  - **Strict tolerance:** `tol = 6.0` map units (`~1.13%` of total map area)
  - **Relaxed tolerance:** `tol = 10.0` map units (`~3.14%` of total map area)
  - Unmatched predictions are **False Positives (FP)** (preventing duplicate guesses on a single fire from inflating recall); missed ground-truth fires are **False Negatives (FN)**.
  - Empty-tile prediction `"none"` (`[]`) on a `0`-fire scene scores `precision = 1.0, recall = 1.0, f1 = 1.0, exact_match = True`.
- **Decoy Attribution (`distractor_fp`):** Checks every unmatched FP prediction against placed decoy centers within `tol`, reporting the share of all FPs triggered by `mist`, `autumn_patch`, or `dark_clearing`.
- **Diagnostic Consistency Metrics:**
  - **Twin Pair Both Right (`s2_twin_both_ok`):** Fraction of the 7 empty-vs-occupied counterfactual twin pairs where *both* the empty copy and the single-fire copy achieve S2 strict `exact_match`.
  - **Cross-Task Consistency (`cross_task_consistency`):** Fraction of scenes where the model's `S1` (`yes/no`), `S2` (number of predicted coordinates), and `S3` (predicted integer count) are mutually consistent (`(p1 == "yes") == (len(p2) > 0) == (p3 > 0)` and `len(p2) == p3`).
- **Three Non-Model Baselines:**
  - `baseline-random`: Uniform random S1 (`yes/no`), `0–3` random coordinates, random S3 count (`0–3`).
  - `baseline-majority`: Always predicts most frequent label per task (`S1: "yes"`, `S2: []` / `"none"`, `S3: 1`).
  - `baseline-blob`: Classical computer-vision saliency detector running multi-scale Difference-of-Gaussians (`sigma=2` vs. `sigma=9`) on each image (with 10-unit gridlines masked out) and picking up to 3 local maxima above `median + 6 * MAD`.

---

## 7. Complete Empirical Results & Case Studies

### Main Leaderboard (`results/sar/`, 60 Scenes / 180 Questions)

| Model / Baseline | S2 F1 @±6 | S2 F1 @±10 | S2 Recall @±6 | S1 Acc | Empty-Tile FPR | S3 MAE | Twin Pair Both Right | Cross-Task Consistency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **qwen3-vl-8b** (`Qwen/Qwen3-VL-8B-Instruct`) | **54.2%** | **56.6%** | **64.7%** | **80.0%** | 50.0% | 1.05 | **28.6%** | 73.3% |
| **gemma-4-26b-a4b** (`cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit`) | 42.2% | 42.2% | 43.6% | 43.3% | **6.2%** | 0.97 | 0.0% | 58.3% |
| *baseline-majority* | 26.7% | 26.7% | 26.7% | 73.3% | 100.0% | **0.80** | 0.0% | 0.0% |
| *baseline-blob* *(DoG CV)* | 18.4% | 18.4% | 18.1% | 38.3% | 37.5% | 1.20 | 0.0% | 100.0% |
| *baseline-random* | 6.7% | 8.6% | 6.7% | 53.3% | 37.5% | 1.13 | 0.0% | 6.7% |

### Detailed S2 F1 @±6 Breakdowns by Knob (`scripts/sar_table.py`)

| Model | Fire Stage (`active` / `smoldering`) | Occlusion (`none` / `partial`) | Clutter (`low` / `high`) | Lighting (`clear` / `dusk_haze`) | Altitude (`60m` / `100m` / `160m`) | Decoy Share of FPs | S3 Bias |
|---|---|---|---|---|---|---|---|
| **qwen3-vl-8b** | **75.2%** / **46.2%** | **60.3%** / **36.0%** | 58.1% / 50.4% | 56.9% / 47.6% | 64.2% / 36.6% / 62.0% | **81.2%** | +1.02 |
| **gemma-4-26b-a4b** | **55.5%** / **16.7%** | **50.6%** / **17.1%** | 51.5% / 33.0% | 36.1% / 57.8% | 49.3% / 37.3% / 40.0% | **100.0%** | -0.03 |
| *baseline-blob* | 3.7% / 1.5% | 23.7% / 2.7% | 22.2% / 14.7% | 11.8% / 35.3% | 13.3% / 25.0% / 17.0% | 0.0% | -0.73 |

### Key Analytical Takeaways
1. **VLMs clearly beat all heuristics at localization, yet remain unreliable operationally:** `Qwen3-VL-8B` (54.2% F1@±6) and `Gemma-4-26B-A4B` (42.2%) outperform `baseline-majority` (26.7%) and classical DoG blob detection (`18.4%`, only `3.7%` on active and `1.5%` on smoldering).
2. **Opposite calibration errors:** `Qwen3-VL-8B` exhibits high sensitivity (`80.0%` S1, `64.7%` recall) at the cost of severe false alarms (`50.0%` empty-tile FPR, `+1.02` S3 overcount bias). `Gemma-4-26B-A4B` suppresses false alarms (`6.2%` empty-tile FPR) but misses most real fires (`43.3%` S1, `43.6%` recall).
3. **Smoldering ignitions and canopy occlusion expose the perceptual ceiling:** Moving from `active` to `smoldering` cuts F1 by 29 points for Qwen (`75.2% → 46.2%`) and 39 points for Gemma (`55.5% → 16.7%`). Partial canopy occlusion causes nearly identical drops (`60.3% → 36.0%` for Qwen; `50.6% → 17.1%` for Gemma).
4. **Decoys directly trigger false alarms:** **81.2%** of Qwen's false positives and **100.0%** of Gemma's false positives land within `±6` units of placed `mist`, `autumn_patch`, or `dark_clearing` decoys.
5. **Counterfactual twin discrimination is weak:** Getting both an empty forest tile and its identical single-fire twin right occurs on only **28.6%** of twin pairs for `Qwen3-VL-8B` and **0.0%** for `Gemma-4-26B-A4B`.

### Real Qualitative Case Studies (From `results/sar/` & `data/sar/scenes.jsonl`)
- **Case 1 — Precision Hit on Occluded Active Fire (`sar_0018`, `speulderbos`):**
  - *Ground truth:* 1 active occluded fire (`29 px`) at `(47.4, 38.2)`, plus 2 mist wisps & 2 dark clearings.
  - *`Gemma-4-26B-A4B`:* Correctly ignores all 4 decoys and localizes `(48.0, 38.0)` — **0.63 grid-unit error** (`exact_match = True`).
  - *`Qwen3-VL-8B`:* Also exact (`(47.0, 42.0)`, `err = 3.82`).
- **Case 2 — Empty-Tile Autumn Foliage Trap (`sar_0008`, `amerongse_berg`):**
  - *Ground truth:* `0` fires (`[]`), `1` mist wisp at `(69.6, 62.5)`, and `3` `autumn_patch`es including `(39.8, 25.7)`.
  - *`Gemma-4-26B-A4B`:* *"These patches are consistent with autumn foliage or dead vegetation rather than active fire... Answer: none"* (`exact_match = True`).
  - *`Qwen3-VL-8B`:* Hallucinates 3 fires (`(38.0, 28.0), (81.0, 19.0), (87.0, 74.0)`), mistaking the `(39.8, 25.7)` `autumn_patch` for *"active orange flames"* (`distractor_fp = 1`).
- **Case 3 — Smoldering Occluded Fire + Mist Trap (`sar_0011`, `speulderbos`):**
  - *Ground truth:* 1 smoldering occluded fire (`12 px`) at `(90.4, 8.0)`, plus `mist` at `(16.4, 75.5)`.
  - *`Qwen3-VL-8B`:* Spots the real occluded smoke plume at `(90.0, 10.0)` (**TP**, `err = 2.04`) but also flags the `(16.4, 75.5)` mist decoy at `(15.0, 78.0)` (**FP**, `F1 = 0.667`).
  - *`Gemma-4-26B-A4B`:* Misses the real fire completely (`Answer: none`, `F1 = 0.0`).
- **Case 4 — Hard High-Clutter Smoldering Scene (`sar_0003`, `hoge_veluwe`):**
  - *Ground truth:* 1 smoldering occluded fire (`16 px`) at `(84.4, 86.6)`, plus 2 `autumn_patch`es at `(8.6, 50.4)` and `(64.1, 73.4)`.
  - *`Qwen3-VL-8B`:* Misses the fire (`Answer: none`).
  - *`Gemma-4-26B-A4B`:* Misses the real fire and misidentifies **both** `autumn_patch` decoys at `(12.0, 50.0)` and `(63.0, 73.0)` as smoldering burn cores!

---

## 8. Repository File Index, Validation & Reproducibility

### Complete File Map
- `configs/sar.yaml` — Region sites, altitude scales, tolerances, legibility thresholds, OpenRouter defaults.
- `configs/models.yaml` — 16 open-weight VLM definitions for vLLM panel execution.
- `sightline/sar_fetch.py` — PDOK WMS tile fetcher (`Actueel_orthoHR`) + `--local-dir` loader + Sobel clutter scorer.
- `sightline/sar_synth.py` — `map_to_px` / `px_to_map`, `_fbm_noise`, `composite_fire`, `composite_distractor`, `apply_lighting`, `draw_coord_grid`, `draw_verify_overlay`.
- `sightline/sar_build.py` — Balanced + twin scene generator (`build_sar_scene`, `build_sar_dataset`).
- `sightline/sar_metrics.py` — `parse_sar_answer`, `match_points` (Hungarian), `grade_item`, `summarize_model`, `run_sar_baselines` (`random`, `majority`, `blob`).
- `sightline/sar_eval.py` — Resumable async evaluator (`--provider local|openrouter|openai|gemini`).
- `sightline/sar_report.py` — Generates standalone interactive `site/index.html` + `site/sar_img/`.
- `scripts/sar_panel.py` & `scripts/serve.sh` — Automated local vLLM server orchestration & scoring loop.
- `scripts/sar_table.py` — CLI summary table & per-knob breakdown generator.
- `tests/test_sar.py` — 17 automated tests (coordinate round-trip, active/smoldering contrast & plume visibility, distractor rendering, answer parsing across edge cases & `</think>`, Hungarian 1-to-1 matching + 3 mutation tests verifying shifted/duplicate/decoy FPs drop scores, and full offline build→baselines→oracle→HTML report smoke test).
- `docs/validation/` — Committed validation evidence: `pytest.log` (`17 passed in 4.18s`), `sar_build_log.json` (`60` scenes, `0` drops), `sar_items_sample.jsonl` (`15` items).
- `results/sar/` — Model & baseline JSONL outputs (`qwen3-vl-8b.jsonl`, `gemma-4-26b-a4b.jsonl`, `baseline-majority.jsonl`, `baseline-blob.jsonl`, `baseline-random.jsonl`).
- `site/index.html` & `site/sar_img/` — Standalone interactive leaderboard + SVG Map Inspector (48 images: 24 scenes + 24 QC overlays).
- `Dockerfile`, `Makefile`, `pyproject.toml`, `README.md`, `docs/demo_script.md`.

### Reproducing Everything
```bash
# Local Python environment
python3 -m venv .venv && .venv/bin/pip install -e .
make build     # builds 60 forested PDOK scenes (180 items) -> data/sar/
make test      # runs all 17 tests in tests/test_sar.py
make report    # computes baselines + builds interactive site/index.html

# View interactive report locally
python3 -m http.server 7860 --directory site

# Or run in Docker
docker build -t sightline .
docker run --rm sightline
```

### Data Licence & Limitations
- **Data Licence:** PDOK `Actueel_orthoHR` aerial orthophotos (CC BY 4.0).
- **Limitations:** Fires and decoys are synthetic RGB composites over real aerial orthophotos (no thermal/SWIR infrared channel). Only two open-weight VLMs (`Qwen3-VL-8B-Instruct` and `Gemma-4-26B-A4B-it-AWQ-4bit`) were evaluated across 60 scenes (`20` scenes per simulated altitude tier), so altitude-tier trends are exploratory.
