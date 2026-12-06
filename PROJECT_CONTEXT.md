# SightLine & SightLine Fire-SAR — Complete Team Context Document

**Event:** Innodata AI Hackathon 2026 — **Track 2: Visual Problem & Model Evaluation**  
**Repository:** `https://github.com/Bhuvan171/sightline` (branch `main`)  
**Deadline:** 6 December 2026, 23:59 IST  

> **Note for AI Agents:** This project is **Track 2 (Visual Problem & Model Evaluation)**. Track 1 rules (`pallets/click`, `colinhacks/zod`, `open-source-parsers/jsoncpp`, Harbor `v0.25.x`, `nop`/`oracle` checks) **do NOT apply**.  
> Use this document as the single source of truth for **coding agents**, **slide/PPT generation**, and **demo video scripting**.

---

## 1. Executive Summary & Two-Stage Engineering Story

We built an automated **disaster-response drone visual task factory** over **real terrain and real high-res aerial imagery**, exposing two distinct perception failures in frontier open-weight VLMs:

1. **Module 1 — SightLine (3D Off-Camera Line-of-Sight)** *(fully evaluated across 16 open-weight VLMs from 8 families, 2B–32B, 2 LoRA fine-tunes, and 5 rule baselines).*
   - Renders oblique drone-style views and top-down contour maps of real terrain (**AHN4 0.5 m lidar + BAG buildings + PDOK aerial photos** in South Limburg, Netherlands, and **Copernicus GLO-30 + Sentinel-2** in Chamoli, Uttarakhand, India).
   - The image is taken from an elevated **camera**, while the question asks what a **drone hovering elsewhere** can see (e.g., *"Can the drone see the person at target B?"*).
   - Every answer is triple-verified independently before any model sees the image (exact grid walk + Open3D BVH raycast + drone-eye depth render) and filtered for **≥ 8 px visual legibility**.

2. **Module 2 — SightLine Fire-SAR (`sar-fire-v1`: Early-Stage Forest Fire Detection & Localization)** *(pivoted from the people-search pilot, built on 60 live forested PDOK scenes / 180 items with 0 drops, ready for the GPU vLLM panel).*
   - Composites **physically grounded early-stage forest fires** onto **real 8 cm/px PDOK wooded aerial orthophotos** across 6 forested Dutch sites (`vijlenerbos`, `hoge_veluwe`, `veluwezoom`, `utrechtse_heuvelrug`, `amerongse_berg`, `speulderbos`).
   - Each fire combines a jagged charred burn scar, `active` flame tongues or `smoldering` ember glow, optional partial tree-canopy occlusion, and a billowing directional smoke plume with subtle ground shadow — alongside **realistic wildfire false-positive distractors** (`mist`, `autumn_patch`, `dark_clearing`).
   - Overlays a crisp **`0–100` numeric coordinate grid** and grades **S1** (Presence / Empty-Tile False Alarm), **S2** (`(x, y)` Ignition-Core Localization via 1-to-1 Hungarian bipartite matching at `±6` / `±10` Euclidean tolerance), and **S3** (Counting `0–3`), plus **counterfactual empty-vs-occupied twin pairs** and **cross-task consistency**.

### Two Empirical Self-Audit Iterations (Key Strength for Judges)
1. **SightLine 3D (`v1 → v2`):** In `v1`, 95% of Netherlands `no` items were decided by ~2 px ground bumps — geometrically true but visually illegible. `v2` added `gap_px >= 8 px` legibility filtering and a legible target sampler (`results/v1/` kept for the record).
2. **SAR (`muted-people pilot → Fire-SAR pivot`):** On the 60-scene muted-people pilot (`22–32 px` at 30 m, `9–13 px` at 100 m), `Qwen3-VL-8B` answered `"nobody"` on 44/44 occupied tiles and `Gemma-4-26B` on 43/44, while 75–83% of their sparse marks hit rock/log/pack distractors — yet enlarging people in bright yellow looked artificial. We documented that failure honestly and pivoted to **early-stage forest fires** (`active` vs `smoldering`, `60m/100m/160m`, smoke plumes, canopy occlusion, `mist`/`autumn_patch`/`dark_clearing` traps) — visually identifiable by eye yet resistant to classical blob detection (`baseline-blob` S2 F1@6 = **18.4%**).

---

## 2. Alignment with Track 2 Judging Criteria & Deliverables

| Criterion (Weight) | How Our Project Satisfies It |
|---|---|
| **Working implementation & repeatability (25%)** | Fully seeded, config-driven, end-to-end Python pipelines (`configs/v2.yaml`, `configs/sar.yaml`, `Makefile`, `Dockerfile`). SightLine 3D spans ~4,800+ scenes across 4 splits & 2 regions; Fire-SAR builds 60 live PDOK scenes in ~45s with 0 drops and runs cross-platform with zero OpenGL dependency. |
| **Validity & validation evidence (25%)** | **SightLine 3D:** 3 independent solvers (`los.py`, `raycast.py`, `render.py`, <0.01% disagreement), `gap_px >= 8 px`, 71 unit/property tests (`tests/`), `scripts/verify_item.py` live triple-verification tool, shortcut balancing (camera=50%, majority=50%), text height-table ablation (99–100%).<br>**Fire-SAR:** Exact ignition-core GT, `min_contrast >= 18.0`, `images_verify/` QC overlays with 4× zoom strips, `baseline-blob` DoG anomaly detector (`S2 F1@6 = 18.4%`), 17 unit/mutation tests (`tests/test_sar.py`). |
| **Meaningful variation (20%)** | **SightLine 3D:** T1 (yes/no), T2 (multi-target set), T4 (lowest altitude), counterfactual twins, monotonic ladders, two-way symmetry, text height table, LLM-rewritten incident briefs (`sightline/briefs.py`), oblique vs. top-down views, NL vs. Himalaya.<br>**Fire-SAR:** S1 (presence), S2 (`(x, y)` localization), S3 (counting), empty-vs-occupied twins, cross-task consistency, and 6 knobs (`60m`/`100m`/`160m` altitude, `low`/`high` clutter, `active`/`smoldering` fire stage, `none`/`partial` occlusion, `clear`/`dusk_haze` lighting, `0–3` fire count). |
| **Original approach & engineering judgement (15%)** | Novel off-camera 3D visibility + physically grounded early wildfire localization; two documented empirical iterations (`v1 → v2`, `people → fire`); candid limitations (admitting LoRA mostly learned height cue); GPU budgeting in `configs/models.yaml`. |
| **Practical impact & communication (15%)** | Disaster drone ops (radio-relay placement, flood/landslide rescue, early wildfire ignition spotting where false negatives miss fires and false positives waste aerial tankers on morning mist/autumn foliage); interactive HTML reports (`site/index.html`, `site/sar.html`). |

### Five Submission Deliverables (Participant Guide Page 3)
1. **Runnable Source Code:** Clean repo + `Makefile` + `Dockerfile` + `README.md`.
2. **Sample Outputs:** `results/v1/`, `results/v2/` (16 VLMs + 2 fine-tunes + 5 baselines), `results/sar/` (baselines ready; GPU VLM panel pending on Fire-SAR), `site/img/q/` (72 images), `site/sar_img/` (48 images + QC crops), `docs/validation/sar_items_sample.jsonl`.
3. **Validation Evidence:** `docs/validation/pytest.log`, `docs/validation/pytest_dockerfile_env_py311.log` (85 passed in Dockerfile env), `docs/validation/v2_*_build_log.json`, `docs/validation/sar_build_log.json`, `tests/test_sar.py` (17 tests).
4. **Technical Explanation:** `README.md`, `TerrainSight_Brief.md`, `docs/superpowers/specs/2026-12-02-sightline-design.md`, and this `PROJECT_CONTEXT.md`.
5. **Walkthrough Demo:** Script in `docs/demo_script.md` (and Section 8 below) — ready to record the final 2–3 minute video.

---

## 3. Complete Repository Map

### Configs & Infrastructure
- `configs/v1.yaml`, `configs/v2.yaml` — SightLine 3D LoS build configs (`v2` adds `legible: gap_px >= 8.0`).
- `configs/models.yaml` — 18 vLLM model definitions across 8 families (`Qwen`, `Gemma`, `GLM`, `InternVL`, `MiMo`, `Mistral`, `Molmo`, `Nemotron`), precision, `think`, `fold_system`, and `args`.
- `configs/sar.yaml` — Fire-SAR config (`version: sar-fire-v1`, `1024×1024`, `border_px: 40`, `strict: 6.0`, `relaxed: 10.0`, `60m/100m/160m` altitudes, 6 forested Dutch PDOK sites).
- `Dockerfile`, `Makefile` (`test`, `report`, `build-smoke`, `sar-test`, `sar-build`, `sar-report`, `sar-panel`), `pyproject.toml`.

### SightLine 3D LoS (`sightline/`)
- `fetch.py` / `prepare.py` — Downloads AHN4 0.5 m DSM/DTM, BAG building footprints, PDOK 2020 aerial photos, Copernicus GLO-30, Sentinel-2.
- `terrain.py` — Single consistent triangulated mesh (`DTM + BAG building footprints at DSM height`).
- `los.py` — **Solver A:** Exact piecewise-linear grid walk with Earth curvature/refraction (`k = 0.13`) and critical height $h^*$.
- `raycast.py` — **Solver B:** Open3D BVH raycasting against the exact same triangle mesh.
- `render.py` — **Solver C + View Renderer:** PyRender (`EGL` on Linux) oblique camera view + top-down contour map + baked Lambertian hillshade + drone-eye depth check.
- `scene.py`, `items.py`, `briefs.py`, `validate.py` — Stratified sampling, `T1`/`T2`/`T4`/`sym`/`twin_alt`/`ladder`/`text` generation, two-family LLM briefs (`gemma-4-26b-a4b` writer + cross-family read-back), label collision & balance checks.
- `evaluate.py`, `baselines.py`, `metrics.py`, `report.py` — Async vLLM evaluator, 5 rule baselines, scene-bootstrap 95% CIs, and `site/index.html` builder.
- `finetune/make_sft.py`, `finetune/make_subset.py`, `finetune/train.py` — Solver-reasoned SFT data + LoRA training for `Qwen3-VL-8B-Instruct`.
- `scripts/verify_item.py` — Live single-item verification printing Solvers A, B, C, brute-force 200k-sample cross-check, and pixel legibility.

### SightLine Fire-SAR (`sightline/sar_*.py`)
- `sar_fetch.py` — Fetches 8 cm/px `Actueel_orthoHR` tiles from PDOK WMS (or `--local-dir`), computes Sobel luminance `clutter_score` split into `low`/`high`.
- `sar_synth.py` — `map_to_px` / `px_to_map` (`0–100` <-> `1024×1024` with `border_px=40`), domain-warped FBM `composite_fire` (charred scar, `active` flame tongues / `smoldering` embers, partial canopy occlusion, billowing downwind smoke plume + ground shadow), `composite_distractor` (`mist`, `autumn_patch`, `dark_clearing`), `apply_lighting` (`clear` / `dusk_haze`), `draw_coord_grid`, and `draw_verify_overlay` (green `±6` circles + 4× zoom strip).
- `sar_build.py` — Builds balanced scenes + counterfactual empty-vs-occupied twin pairs, enforces legibility (`min_core_px=10`, `min_contrast=18.0`, `min_edge_margin_u=7.0`, `min_sep_u=14.0`), emits `S1`/`S2`/`S3` items (`data/sar/items.jsonl`, `scenes.jsonl`, `build_log.json`).
- `sar_metrics.py` — `parse_sar_answer`, 1-to-1 Hungarian matcher (`scipy.optimize.linear_sum_assignment`), distractor-triggered FP check, twin & cross-task consistency metrics, `fire_stage` breakdown, plus `random`, `majority`, and classical DoG `blob` baselines.
- `sar_eval.py` — Async OpenAI-compatible evaluator supporting `--provider local|openrouter|openai|gemini`, `--fold-system`, `--top-p`, resumable JSONL output.
- `sar_report.py` — Builds `site/sar.html` with leaderboard, knob breakdowns (`altitude_tier`, `clutter_tier`, `fire_stage`, `occlusion`, `lighting`), and interactive SVG Map Inspector.
- `scripts/sar_panel.py` & `scripts/sar_table.py` — Runs cached vLLM models from `configs/models.yaml` on `data/sar/items.jsonl`, refreshes `results/sar/` + `site/sar.html`, and prints markdown leaderboard tables for `README.md`.

### Tests & Validation Docs
- `tests/test_*.py` — 71 existing SightLine tests (`48` non-render + `23` render/scene/items requiring Linux EGL/OSMesa).
- `tests/test_sar.py` — 17 offline Fire-SAR tests (coords, `active`/`smoldering` fire contrast & plume visibility, `mist`/`autumn_patch`/`dark_clearing` distractors, S1/S2/S3 parsing, Hungarian matching + mutation tests, end-to-end build/baselines/oracle/report smoke test).
- `docs/validation/` — `pytest.log`, `pytest_dockerfile_env_py311.log`, `v2_*_build_log.json`, `sar_build_log.json`, `sar_items_sample.jsonl`.

---

## 4. Verified Results & Hard Numbers (Safe to Quote in Slides & Video)

### A. SightLine 3D LoS Results (`results/v2/`, Shared Leaderboard: 266 NL / 480 Himalaya Drone-View Yes/No)

| Model / Rule | NL % (95% CI) | Himalaya % (95% CI) | Where Height Rule Is Wrong % | Height Table (Text) % | Says "Yes" When Blocked % |
|---|---:|---:|---:|---:|---:|
| **Qwen3.8-27B-INT4** *(reasoning)* | **61.7** (56.0–67.5) | 50.0 (45.3–54.3) | 48.6 | 98.8 | 54.9 |
| *Rule: a higher drone sees more* | *59.8 (53.9–66.0)* | *51.7 (47.4–56.0)* | *–* | *–* | *40.6* |
| **Qwen3-VL-32B-Instruct-FP8** | 59.0 (53.0–64.4) | 51.2 (46.7–55.9) | **60.7** *(61.8 on full 969)* | 77.5 | 71.4 |
| **Gemma-4-31B-it-AWQ-4bit** | 57.5 (51.8–63.1) | 50.6 (46.0–55.0) | 51.4 | **100.0** | **33.1** |
| **Qwen3-VL-8B + LoRA (NL)** | 57.5 (51.5–63.7) | 52.1 (47.9–56.3) | 42.1 | 62.5 | 68.4 |
| **Qwen3-VL-30B-A3B-FP8** | 54.5 (48.5–60.1) | 54.0 (49.6–58.5) | 48.6 | 70.0 | 69.9 |
| **Qwen3-VL-8B-Instruct** *(base)* | 50.0 (43.9–56.3) | 48.3 (44.3–52.6) | 49.5 | 51.2 | 97.7 |
| **Qwen3-VL-8B-Thinking** | 48.9 (43.2–54.9) | 50.6 (46.8–54.9) | 48.6 | 56.2 | 99.2 |
| *Rule: copy camera / majority* | *50.0* | *50.0* | *–* | *–* | *90.2 / 100.0* |

**Key SightLine 3D Findings:**
- **Full NL set (2,386 T1 oblique items):** `Qwen3-VL-8B` jumps from **49.4%** → **64.8%** after LoRA (vs. height rule **59.4%**), but scores **48.5%** on the 969 items where the height rule fails (`Qwen3-VL-32B` gets **61.8%** there). Mixing Himalayan training data yields **62.1%** NL / **50.1%** Himalaya (99.7% "yes" rate).
- **Strong "yes" bias:** Median model says *"yes"* to **82%** of blocked views (2B–8B models say *"yes"* 95–100% of the time).
- **Perception vs. geometry gap:** Models ace the exact text height table (`Gemma-4-31B`: **100%** shared / **99.0%** full; `Qwen3.8-27B`: **98.8%**) yet fail from the rendered photo (~57.5–61.7%).
- **T2 multi-target set (16 classes, random = 6.25%):** `Gemma-4-31B` = **34.5%** (`n=148`), `Qwen3-VL-32B` = **20.9%**, `Qwen3-VL-8B-ft` = **55.4%**.
- **T4 lowest height (5 classes, random = 20%):** Mode collapse — `Gemma-4-31B` = **2.1%**, `Qwen3-VL-32B` = **4.3%** (picks `90 m` on 40/47 items), `Qwen3-VL-8B-ft` = **38.3%** (predicts `20 m` on 47/47 items).

### B. SAR People Pilot (Why We Pivoted) vs. New Fire-SAR (`sar-fire-v1`)
- **People Pilot Failure (60 scenes, 180 items):** `Qwen3-VL-8B` (S2 F1@6 = 29.4%, S1 acc = 26.7%) said `yes` on **0/44** occupied tiles; `Gemma-4-26B` (S2 F1@6 = 28.6%, S1 acc = 28.3%) said `yes` on **1/44**; 75–83% of their sparse marks hit distractors; **0%** twin pairs right.
- **New Fire-SAR (`sar-fire-v1`) 60-Scene Build (180 items, 0 drops):**
  - `by_altitude`: `60m: 20, 100m: 20, 160m: 20` | `by_clutter`: `low: 30, high: 30`
  - `by_fire_stage`: `active: 18, smoldering: 26, none (empty): 16` | `by_occlusion`: `none: 45, partial: 15` | `by_lighting`: `clear: 43, dusk_haze: 17`
  - **Baselines:**

| Baseline | S1 Presence Acc | S1 Empty FPR | S2 F1 @±6 | S2 F1 @±10 | S3 Count Acc | S3 MAE |
|---|---:|---:|---:|---:|---:|---:|
| `*baseline-majority*` | 73.3% | 100.0% | 26.7% | 26.7% | 35.0% | 0.80 |
| `*baseline-blob*` *(DoG CV)* | 55.0% | 43.8% | **18.4%** *(17.0% active / 7.6% smoldering)* | 18.4% | 23.3% | 1.20 |
| `*baseline-random*` | 53.3% | 37.5% | 6.7% | 8.6% | 23.3% | 1.13 |

*(VLM Fire-SAR panel results will populate `results/sar/*.jsonl` after running `scripts/sar_panel.py` on the GPU server.)*

### C. Positioning vs. Existing Benchmarks (For Related Work Slide)
- **CLEVR:** Programmatic exact GT + knobs, but synthetic tabletop blocks & camera-relative relations (saturated ~95%+). SightLine moves to **real terrain & off-camera 3D geometry** (~50–62%).
- **ChartQA:** Exact underlying numeric data; SightLine's text height-table ablation plays the same diagnostic role as giving a chart's raw CSV table to isolate **perception failure vs. reasoning failure**.
- **VQA v2:** Real-world visual complexity + paired complementary counterfactuals; SightLine uses **counterfactual twins** (altitude twins in 3D LoS; empty-vs-occupied twins in Fire-SAR) with **exact programmatic GT** rather than noisy crowdsourced labels.

---

## 5. Technical Gotchas & Environment Notes (For Coding Agents)

1. **`data/` is gitignored:** Large intermediate `data/` directories are not committed. Regenerate Fire-SAR via `make sar-build`; sample images live in `site/img/q/` and `site/sar_img/`.
2. **`pyrender` vs. `PyOpenGL` pin conflict:** `pyproject.toml` lists both `pyrender==0.1.45` (pins `PyOpenGL==3.1.0`) and `PyOpenGL==3.1.7`. Install with `pip install --no-deps pyrender==0.1.45` (already handled in `Dockerfile`).
3. **OpenGL platform (`EGL` vs. `OSMesa` vs. macOS):**
   - `sightline/render.py` defaults `PYOPENGL_PLATFORM=egl` (Linux GPU headless rendering).
   - `Dockerfile` uses `PYOPENGL_PLATFORM=osmesa` for CPU Docker containers.
   - On macOS, render tests fail (`EGL` unavailable), while all 48 non-render SightLine tests + 17 Fire-SAR tests (`65 passed`) run cleanly; `open3d==0.18.0` avoids `/opt/homebrew/opt/libusb` on macOS arm64 without `/opt/homebrew`.
4. **vLLM model quirks (`configs/models.yaml`):**
   - `molmo2-o-7b` requires `--fold-system`; reasoning models (`think: true`) use `--temperature 0.6 --top-p 0.95 --max-tokens 4096`; `scripts/serve.sh` requires a `tmux` session named `sightline`.

---

## 6. Slide Deck (PPT) Blueprint (12 Slides)

1. **Title:** *SightLine & SightLine Fire-SAR — Stress-Testing Off-Camera Terrain Geometry & Early Wildfire Detection in VLMs* | Innodata AI Hackathon 2026 · Track 2.
2. **Real-World Problem & Why Errors Matter:** Disaster drone ops — (a) radio-relay / rescue line-of-sight (false `yes` = lost comms), (b) early wildfire spotting (false negative = missed ignition; false positive = wasted air tanker on morning mist or autumn foliage).
3. **Why Existing Benchmarks Miss This:** Comparison table vs. **CLEVR**, **ChartQA**, **VQA v2**.
4. **Module 1 — SightLine 3D Line-of-Sight Pipeline:** AHN4 (0.5 m) + BAG + Copernicus/Sentinel-2 → **3 independent solvers** (<0.01% disagreement) → `v1 → v2` `gap_px >= 8 px` legibility fix. *Visuals:* `site/img/q/nl_test-69GN2_0-40033-T1-B-oblique-base-45.jpg` vs `..._drone.jpg`.
5. **Task Diversity & Shortcut Controls (SightLine 3D):** T1, T2, T4, Twins, Ladders, Symmetry, Text Height Table, LLM Incident Briefs (`gemma-4-26b-a4b` writer + cross-family read-back), blind baselines (`camera=50%`, `majority=50%`, `height rule=59.8%`).
6. **SightLine 3D Findings (16 VLMs, 8 Families):** `Qwen3.8-27B` **61.7%** overall / **48.6%** where height rule fails; `Qwen3-VL-32B` **60.7%** shared / **61.8%** full 969 where rule fails; **99–100%** on text height table vs **57.5–61.7%** on photo; median **82% "yes" bias**; Himalaya ~50%.
7. **LoRA Fine-Tuning Diagnostic (`Qwen3-VL-8B`):** `49.4% → 64.8%` on unseen NL tiles, *but* `48.5%` where height rule fails (`50.1%` Himalaya) — proving naive SFT mostly learns the height cue.
8. **Empirical Pivot (People Pilot → Forest Fire SAR):** Show why we pivoted: on the muted-people pilot `Qwen3-VL-8B` said `yes` on 0/44 occupied tiles and `Gemma-4-26B` on 1/44 (too vague; giant yellow people looked fake). Forest fires are physically grounded, visually identifiable, and safety-critical.
9. **Module 2 — SightLine Fire-SAR (`sar-fire-v1`) Pipeline:** 8 cm/px wooded PDOK sites + jagged charred scar + `active`/`smoldering` fire + partial canopy occlusion + billowing smoke plume + `mist`/`autumn_patch`/`dark_clearing` distractors + `0–100` grid. *Visuals:* `site/sar_img/sar_0001.jpg`, `site/sar_img/sar_0001_gt.jpg`, `site/sar_img/sar_0003_gt.jpg`, `site/sar_img/sar_0017_gt.jpg`.
10. **Fire-SAR Tasks, Knobs & Anti-Shortcut Validation:** S1 (Presence/Empty FPR), S2 (`(x, y)` Hungarian matching at `±6`/`±10`), S3 (Counting), empty-vs-occupied twins (`sar_0002.jpg` vs `sar_0003_gt.jpg`), cross-task consistency, 6 knobs. `baseline-blob` DoG detector scores only **18.4% S2 F1@6** (`7.6%` on smoldering).
11. **Fire-SAR VLM Leaderboard & Failure Analysis:** *(Populate from `scripts/sar_table.py` & `site/sar.html` after GPU run — show S2 F1@±6/±10, `active` vs `smoldering`, `60m → 160m` altitude drop, `mist`/`autumn_patch` false alarms, and SVG inspector screenshots).*
12. **Engineering Rigor, Repeatability & Limitations:** 88 automated tests (unit + property + mutation), `Dockerfile`, `scripts/verify_item.py`, honest limitations (trees excluded in 3D mesh; composited RGB smoke/flames vs thermal IR; no human ceiling study yet).

---

## 7. 3-Minute Walkthrough Video Script & Shot List

*(Also see `docs/demo_script.md` from commit `a193cdc`.)*

- **0:00 – 0:30 | Problem & Dual Benchmark Framing** *(Show `site/index.html` hero + `nl_test-69GN2_0-40033-T1-B-oblique-base-45.jpg` vs `_drone.jpg`)*
  - "Disaster drones need two visual skills: judging 3D line-of-sight from off-camera altitudes, and spotting early wildfires over dense forest. We built **SightLine** and **SightLine Fire-SAR** to test both with exact geometric ground truth."
- **0:30 – 1:10 | SightLine 3D Triple-Check & Live Findings** *(Run `scripts/verify_item.py`, then scroll `site/index.html` leaderboard & Text Height Table chart)*
  - "Every 3D answer is verified three independent ways—exact grid walk, Open3D raycast, and drone depth render—with an 8-pixel legibility filter. Across 16 open-weight VLMs, models hit 99–100% on the text height table but only ~50–62% from the photo, leaning on a blind height cue with an 82% yes-bias."
- **1:10 – 1:40 | Engineering Iteration: People Pilot → Fire-SAR** *(Briefly mention the 0/44 people pilot, then open `site/sar_img/sar_0001.jpg`, `sar_0001_gt.jpg`, and `sar_0003_gt.jpg`)*
  - "Our initial top-down people pilot was too ambiguous—models answered 'nobody' on 43–44 of 44 occupied tiles. So we pivoted to early-stage forest fires: jagged charred scars, active flames or smoldering embers, canopy occlusion, and drifting smoke plumes against mist, autumn foliage, and dark clearing distractors."
- **1:40 – 2:35 | Fire-SAR Live Results & Interactive Map Inspector** *(Open `site/sar.html`, toggle GT green ±6 circles, distractors, and VLM `(x, y)` crosses on `sar_0001` / `sar_0002` / `sar_0003`)*
  - "Classical blob detection gets just 18.4% F1, proving no compositing-artifact shortcut. Our map inspector plots every VLM's predicted ignition coordinates against ground truth and distractors across 60m–160m altitudes and active vs. smoldering fires."
- **2:35 – 3:00 | Repeatability & Wrap-Up** *(Show `pytest -q` + `Dockerfile`)*
  - "Everything is seeded, covered by 88 automated tests, and packaged in Docker for one-command reproduction. Thank you."
