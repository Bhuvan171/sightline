# SightLine v1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate the SightLine drone line-of-sight benchmark from real AHN4 / Copernicus terrain with exact answers, evaluate an open-model panel on it, fine-tune Qwen3-VL-8B, and publish a report.

**Architecture:** A flat Python package `sightline/`. Terrain patches are numpy grids in a local metre frame; one triangulated surface feeds three independent visibility solvers (exact grid walk, Open3D ray cast, rendered depth) and the pyrender/EGL renderer. A build script turns configs into JSONL items + images; an OpenAI-compatible harness scores models served by vLLM; metrics and a static HTML report come last.

**Tech Stack:** Python 3.10, uv venvs (`.venv` core, `.venv-vllm`, `.venv-train`), numpy, rasterio, pyproj, open3d, pyrender + PyOpenGL (EGL), trimesh, Pillow, matplotlib, pandas, statsmodels, scikit-learn, pytest + hypothesis, openai client, gradio, vLLM, transformers + TRL + PEFT.

**Spec:** `docs/superpowers/specs/2026-12-02-sightline-design.md`

## Global Constraints

- Local frame: `z[iy, ix]` with `x = ix*cell` (east), `y = iy*cell` (north), row 0 = **south** (rasters are flipped on load).
- Triangulation (everywhere): cell (ix, iy) splits into `(ix,iy)-(ix+1,iy)-(ix+1,iy+1)` and `(ix,iy)-(ix+1,iy+1)-(ix,iy+1)`.
- Earth curvature with refraction: `R_EFF = 6_371_000 / (1 - 0.13)`; bulge `s*(1-s)*D**2/(2*R_EFF)` added to surface heights.
- Target sighting height 1.5 m above DTM; drone altitude 30–120 m above DTM (NL); drone must clear DSM below it by ≥ 5 m.
- Targets on bare ground (`dsm - dtm < 0.3`), ≥ 4 m from obstacle cells (`dsm - dtm > 2`).
- Altitude margin `|agl - h_star| ≥ 5 m`; tiers hard 5–15, medium 15–40, easy > 40 (calibrated on first 200 items, final values written to the config).
- Images 1024×768, horizontal FOV 60°, camera pitch 25–55°.
- θ bins: 0–45, 45–90, 90–135, 135–180.
- Item answers come only from the solvers. No model or person edits an answer.
- Test tiles never contribute to training data.
- Disk: before each model download, check `df`; proceed only if ≥ 5 GB will remain afterwards, else stop and report.
- GPU: shared A100; use only free memory (`nvidia-smi` before launching).
- Commits only after the user approves committing; no `Co-Authored-By` trailer (user's CLAUDE.md).

## Review Focus

1. Raster row order / coordinate flips: a hill in the NE corner of a raster must be NE in solvers, top-down map and oblique render. Test in Task 2 (`test_orientation_ne_hill`) and Task 5 (`test_topdown_orientation`).
2. Our `project()` vs pyrender's camera: a marker must land on the pixel where the rendered depth equals its distance. Test in Task 5 (`test_project_matches_depth`).
3. Answer parsing of real model output (thinking traces, "Answer: Yes.", "A and C", "{A, C}", "none"). Test in Task 9 (`test_parse_*`).
4. No-data / water cells and patches crossing tile edges must not leave NaNs. Test in Task 2 (`test_fill_nodata`, `test_mosaic_two_tiles`).
5. Balanced selection silently leaving cells short: build must log per-cell counts and fail loudly below the configured minimum. Test in Task 8 (`test_balance_reports_shortfall`).

---

### Task 1: Environment and repo skeleton

**Files:**
- Create: `pyproject.toml`, `sightline/__init__.py`, `tests/__init__.py`, `.gitignore`, `configs/v1.yaml`, `Makefile`

**Interfaces:**
- Produces: importable `sightline`; `configs/v1.yaml` keys used by later tasks: `regions.{nl,himalaya}.{tiles_train,tiles_test,cell,patch_m,target_radius_m,drone_dist_m,agl_m}`, `margins`, `theta_bins`, `image`, `sizes`.

- [ ] **Step 1:** `uv venv .venv -p 3.10` and install core deps; verify `python -c "import open3d, pyrender, rasterio"` with `PYOPENGL_PLATFORM=egl`.
- [ ] **Step 2:** EGL smoke test: render a 2-triangle mesh offscreen with pyrender; expected: non-black image saved to scratch.
- [ ] **Step 3:** Write `.gitignore` (`data/`, `models/`, `results/`, `.venv*`, `runs/`), `configs/v1.yaml`, `Makefile` targets `test`, `fetch`, `build`, `eval`, `report`.
- [ ] **Step 4:** `pytest -q` runs (0 tests) without error.

### Task 2: Data fetch and terrain patches

**Files:**
- Create: `sightline/fetch.py`, `sightline/terrain.py`, `tests/test_terrain.py`

**Interfaces:**
- Produces:
  - `fetch_ahn_tiles(tile_ids: list[str], out_dir: Path) -> list[Path]` (DSM `R_<id>.tif`, DTM `M_<id>.tif` from `https://service.pdok.nl/rws/ahn/atom/downloads/{dsm_05m,dtm_05m}/`)
  - `ahn_tiles_for_bbox(bbox_rd: tuple) -> list[str]` (from the ATOM feed)
  - `fetch_ortho_pdok(bbox_rd, res_m: float, layer: str, out: Path) -> Path` (WMS GetMap in 1000 m chunks, mosaicked GeoTIFF)
  - `fetch_copernicus(lat: int, lon: int, out_dir) -> Path`; `fetch_sentinel2_rgb(bbox_lonlat, date_range, out) -> Path`
  - `@dataclass Patch(dsm: np.ndarray, dtm: np.ndarray, rgb: np.ndarray, cell: float, origin: tuple[float,float], crs: str, name: str)` — arrays float32, row 0 = south; `origin` = world (x, y) of local (0, 0).
  - `make_patch(dsm_paths, dtm_paths, rgb_path, x0, y0, size_m, cell, crs, name) -> Patch` (mosaic, window, resample by mean, fill no-data: DSM ← DTM ← nearest)
  - `save_patch(p, path)`, `load_patch(path) -> Patch` (npz)
  - `height_at(z, cell, x, y) -> np.ndarray` (vectorised, exact on the Global triangulation)
  - `grid_mesh(z, cell) -> tuple[vertices (N,3) float32, faces (M,3) int32, uv (N,2) float32]`
  - `obstacle_distance(p: Patch) -> np.ndarray` (metres to nearest `dsm-dtm>2` cell)

- [ ] **Step 1: Failing tests**
  - `test_height_at_vertices`: `height_at` equals `z` at integer grid points.
  - `test_height_at_triangle_plane`: on a 2×2 grid `[[0,0],[0,10]]` (row0=south), `height_at(x=0.75,y=0.25)` = 2.5 and `(0.25,0.75)` = 2.5 (diagonal split per Global Constraints).
  - `test_grid_mesh_matches_height_at`: random grid; centroid of every 50th face has z equal to `height_at` at its xy.
  - `test_fill_nodata`: NaN block in DSM is filled from DTM; isolated NaN in both is filled; result has no NaN.
  - `test_orientation_ne_hill`: synthetic GeoTIFF (north-up) with a hill in the NE corner → `make_patch` puts the max at high ix and high iy.
  - `test_mosaic_two_tiles`: two adjacent synthetic GeoTIFFs; a window across the seam has no NaN and is continuous.
- [ ] **Step 2:** Run `pytest tests/test_terrain.py -v` → FAIL (missing module).
- [ ] **Step 3:** Implement `terrain.py`; then `fetch.py` (network code, not unit-tested).
- [ ] **Step 4:** `pytest tests/test_terrain.py -v` → PASS.
- [ ] **Step 5:** Fetch the Geul-valley tiles (bbox RD ≈ x 180000–200000, y 305000–325000; pick ~8 tiles with relief) + orthophoto layer closest to the AHN4 flight year at 0.5 m; build 3 km patches at 1 m (`data/patches/nl/*.npz`). Split tiles 6 train / 2 test in `configs/v1.yaml`. Check: print patch relief (max−min DTM) ≥ 60 m for each kept patch.
- [ ] **Step 6:** Commit (if approved).

### Task 3: Solver A — exact grid walk

**Files:**
- Create: `sightline/los.py`, `tests/test_los.py`

**Interfaces:**
- Consumes: `height_at`, Global triangulation.
- Produces:
  - `R_EFF: float`
  - `surface_profile(z, cell, a_xy, b_xy) -> tuple[s: np.ndarray, h: np.ndarray]` — breakpoints (crossings of lines `u=k`, `v=k`, `u−v=m` where `u=x/cell`, `v=y/cell`) plus endpoints, sorted, `s` = fraction from a.
  - `is_visible(dsm, cell, a_xyz, b_xyz, curvature=True) -> tuple[bool, float]` — (visible, min interior clearance in m).
  - `critical_height(dsm, cell, tgt_xyz, obs_xy, curvature=True) -> tuple[float, float]` — (absolute observer z\*, blocking fraction from target). `z* = max over interior breakpoints of z_t + (h(s) + bulge(s) − z_t)/s`, s measured from the target.
  - `fresnel_class(dsm, cell, a_xyz, b_xyz, freq_hz=2.4e9) -> str` in `{"clear","fresnel","blocked"}` (clearance ≥ 0.6·r1 on breakpoints + samples every 0.5 cell).

- [ ] **Step 1: Failing tests**
  - `test_flat_always_visible`: flat grid, any heights > 0 → visible.
  - `test_wall_blocks`: flat grid with a 1-cell-wide wall of 20 m between a(1.5 m) and b(10 m) → not visible; clearance < 0.
  - `test_symmetry` (hypothesis, random smooth grids): `is_visible(a,b) == is_visible(b,a)`.
  - `test_altitude_monotone` (hypothesis): if visible at observer z, visible at z+δ.
  - `test_critical_height_consistency` (hypothesis): `is_visible` at `z*+0.01` is True and at `z*−0.01` is False whenever `z*` is within the grid's range.
  - `test_thin_peak_not_missed`: a single raised vertex of 30 m that a 1-m step sampler would straddle is detected (line passes 0.3 m beside the vertex at grazing height).
  - `test_curvature_drop`: flat grid 15 km long, 30 m cells; mid-path bulge ≈ 3.84 m (tol 0.05).
  - `test_fresnel_radius_case`: flat ground, 2 km link at 2.4 GHz (r_mid ≈ 7.9 m, 0.6·r ≈ 4.7 m): both ends 10 m up → `"clear"`; both ends 4 m up → `"fresnel"`; a 20 m wall mid-path → `"blocked"`.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement (vectorised numpy; dedupe breakpoints with `np.unique` after rounding to 1e-9).
- [ ] **Step 4:** Run → PASS.
- [ ] **Step 5:** Commit (if approved).

### Task 4: Solver B — mesh ray cast

**Files:**
- Create: `sightline/raycast.py`, `tests/test_raycast.py`

**Interfaces:**
- Consumes: `grid_mesh`.
- Produces: `class MeshCaster: __init__(self, z, cell); visible(self, a_xyz: (N,3), b_xyz: (N,3)) -> np.ndarray[bool]` (rays from b to a; blocked if hit at `t < |a−b| − 1e-3`).

- [ ] **Step 1: Failing test** `test_agrees_with_solver_a`: 3 random smooth grids × 500 random pairs; keep pairs with `|clearance| > 0.05 m`; agreement with `is_visible(curvature=False)` = 100%.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement with `open3d.t.geometry.RaycastingScene`. **Step 4:** Run → PASS. **Step 5:** Commit.

### Task 5: Renderer, projection, overlay, Solver C

**Files:**
- Create: `sightline/render.py`, `tests/test_render.py`

**Interfaces:**
- Consumes: `Patch`, `grid_mesh`.
- Produces:
  - `@dataclass Cam(pos: np.ndarray, look_at: np.ndarray, hfov_deg: float = 60, width: int = 1024, height: int = 768)`
  - `class Renderer: __init__(self, patch: Patch, sun_az=315, sun_el=40); render(self, cam: Cam) -> tuple[rgb uint8 (H,W,3), depth float32 (H,W)]` (pyrender EGL; textured mesh; directional sun + ambient; depth = distance along the camera axis, 0 = sky); `drone_sees(self, drone_xyz, tgt_xyz, tol=0.5) -> bool` (Solver C: 128×128, 4° FOV, look-at target, compare centre-pixel depth with distance).
  - `add_haze(rgb, depth) -> rgb`
  - `project(cam, pts: (N,3)) -> tuple[uv (N,2), depth (N,)]`
  - `fit_camera(look_at, az_deg, pitch_deg, pts: (N,3), hfov=60, w=1024, h=768, margin_px=24) -> Cam` (shrinks/grows distance until all points project inside the margin)
  - `draw_overlay(rgb, depth, cam, markers: list[dict]) -> PIL.Image` — marker dict `{label: str, kind: "target"|"drone"|"relay"|"team"|"base", ground_xyz, top_xyz}`; stems and drop lines depth-tested per pixel sample; label heads always drawn; returns also label boxes via `overlay_boxes(...) -> list[tuple]`.
  - `render_topdown(patch, markers, size=1024) -> PIL.Image` (texture × hillshade, 10 m contours, labels; north up).

- [ ] **Step 1: Failing tests**
  - `test_project_matches_depth`: synthetic patch with a 40 m pillar at known xy; camera looking at it; `project(top)` pixel → rendered depth within 1% of projected depth.
  - `test_topdown_orientation`: NE hill shows in the top-right quadrant of `render_topdown` (brightest hillshade gradient / contour density there).
  - `test_solver_c_agrees`: on a synthetic ridge patch, 200 random pairs with `|clearance| > 1 m`: `drone_sees` == `is_visible` for ≥ 99%.
  - `test_overlay_hides_stem_behind_hill`: target behind a ridge from the camera → stem pixels at the target base are not drawn, label head is.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5:** Render one real NL patch view to `runs/smoke/oblique.png` and `topdown.png`; look at them (Read the PNGs) and fix shading/texture alignment until relief and buildings read clearly.
- [ ] **Step 6:** Commit.

### Task 6: Scene sampler and labelling

**Files:**
- Create: `sightline/scene.py`, `tests/test_scene.py`

**Interfaces:**
- Consumes: `Patch`, `height_at`, `obstacle_distance`, `is_visible`, `critical_height`, `MeshCaster`, `Renderer.drone_sees`, `fit_camera`, `project`.
- Produces:
  - `sample_scene(patch, rng, cfg_region, theta_bin: tuple[float,float]) -> dict | None` — scene dict: `{scene_id, patch, seed, targets:[{label, xy, z_ground, z_eye}], drone:{xy, z_ground, agl}, camera:{pos, look_at, az, pitch, hfov, w, h}, theta}`.
  - `label_scene(scene, patch, caster, renderer) -> dict` — adds per target `{drone_vis, cam_vis, h_star, margin, block_frac, block_xy, block_type, agree: {a,b,c}}` and `scene["valid"]`, `scene["drop_reason"]`.
  - `blocker_type(patch, xy) -> str` in `{"terrain","building","trees"}` (DSM−DTM > 2 and footprint/height heuristic).

- [ ] **Step 1: Failing tests** (synthetic patch with a ridge):
  - `test_targets_on_bare_ground`: all targets satisfy bare-ground and obstacle-distance rules.
  - `test_theta_in_bin`: sampled θ lies in the requested bin.
  - `test_all_markers_in_frame`: every marker projects inside the 24 px margin.
  - `test_margin_definition`: `margin == agl - h_star` and `drone_vis == (margin > 0)`.
- [ ] **Step 2–4:** FAIL → implement → PASS. **Step 5:** Commit.

### Task 7: Items, probes and text variant

**Files:**
- Create: `sightline/items.py`, `tests/test_items.py`

**Interfaces:**
- Consumes: labelled scene dict, `fresnel_class`, `surface_profile`.
- Produces: `make_items(scene, cfg) -> list[dict]` emitting item dicts with the spec §11 fields; qtypes `T1, T2, T3, T4, T5`; probes `twin_alt`, `sym`, `ladder`; variants `oblique, topdown, both, text`. Plus `text_profile(scene, target, patch) -> str` (25 m bins, max height) and `answer_format(qtype) -> str`.

- [ ] **Step 1: Failing tests**
  - `test_t1_answer_matches_solver`: T1 answer == `drone_vis`.
  - `test_twin_flips`: altitude twin pair has opposite answers and identical everything except `agl` and question text.
  - `test_ladder_monotone`: ladder answers are non-decreasing in altitude.
  - `test_no_answer_leak`: question text never contains the words visible/blocked/hidden as part of an answer hint, nor numeric h\*.
  - `test_t2_exact_set`: T2 answer is the sorted set of drone-visible labels, `"none"` if empty.
- [ ] **Step 2–4:** FAIL → implement → PASS. **Step 5:** Commit.

### Task 8: Build pipeline (balanced, validated datasets)

**Files:**
- Create: `sightline/build.py`, `sightline/validate.py`, `tests/test_build.py`

**Interfaces:**
- Consumes: Tasks 2–7.
- Produces: CLI `python -m sightline.build --config configs/v1.yaml --split {train,nl_test,him_test} --out data/v1 [--limit N]` → `data/v1/<split>/items.jsonl`, `images/*.png|jpg`, `scenes.jsonl`, `build_log.json` (drops by reason, A/B/C disagreement rate before filtering, per-cell counts). `select_balanced(items, cells, per_cell, rng) -> list[dict]`; `check_legibility(boxes, w, h, margin=24) -> bool`.

- [ ] **Step 1: Failing tests**
  - `test_balance_equal_cells`: synthetic item pool → selected items have equal counts per (θ bin × tier × drone_vis × cam_vis) cell.
  - `test_balance_reports_shortfall`: pool short in one cell → raises `ValueError` naming the cell when below `min_per_cell`.
  - `test_legibility_overlap`: overlapping boxes → False.
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5 (Day-1 gate):** `python -m sightline.build --split nl_test --limit 200` runs; open 10 random images; check answers by eye against drone's-eye renders.
- [ ] **Step 6:** Calibrate margin tiers from the 200 items (aim: easy tier ≥ 80% for Qwen3-VL-8B is NOT required; tiers set so each has ≥ 25% of items); write values to config.
- [ ] **Step 7:** Commit.

### Task 9: Evaluation harness

**Files:**
- Create: `sightline/evaluate.py`, `tests/test_evaluate.py`, `scripts/serve.sh`

**Interfaces:**
- Produces: `parse_answer(qtype, text) -> str | None`; `build_messages(item, data_root) -> list[dict]` (OpenAI format, images as base64 data URLs); CLI `python -m sightline.evaluate --items PATH --model NAME --base-url URL --out results/<run>/<model>.jsonl [--concurrency 16] [--max-tokens 1024|4096] [--temperature 0]`; resumable (skips ids already in the output). `scripts/serve.sh <hf_id> <port> [extra vllm args]` starts vLLM in tmux session `sightline`.

- [ ] **Step 1: Failing tests** `test_parse_yes_no` ("Answer: Yes." → yes; "...thinking... Answer: no" → no; missing → None), `test_parse_set` ("Answer: A and C", "{C, A}", "A,C" → "A,C"; "none" → "none"), `test_parse_letter` ("Answer: (P3)" → "P3"), `test_parse_last_answer_wins`.
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Install `.venv-vllm`; disk check; download Qwen3-VL-8B-Instruct; serve; evaluate the 200 Day-1 items. **Gate:** results file with 200 parsed answers.
- [ ] **Step 6:** Commit.

### Task 10: Metrics, baselines and shortcut tests

**Files:**
- Create: `sightline/metrics.py`, `sightline/baselines.py`, `tests/test_metrics.py`

**Interfaces:**
- Produces: `load_results(paths) -> pd.DataFrame` (joined with items); `accuracy_table(df, by: list[str]) -> pd.DataFrame` (acc, chance-corrected, 95% CI by scene bootstrap, n); `ego_metrics(df) -> dict` (camera-follow rate on conflicts, agree−conflict gap, logistic coefficients); `twin_metrics(df)`; `consistency_metrics(df)`; `difficulty_map(df) -> pd.DataFrame` (logit coefficients per knob); baselines `random, majority, camera_answer, nearest_visible, highest_alt` as fake result files; `text_shortcut_probe(items, k=5) -> float` (TF-IDF + logistic regression on question text, k-fold accuracy).

- [ ] **Step 1: Failing tests** `test_bootstrap_ci_contains_mean`, `test_ego_rate_all_camera` (predictions = camera answer → camera-follow rate 1.0 on conflicts), `test_twin_both_correct`, `test_consistency_counts_violation` (yes at 60, no at 90 → 1 violation).
- [ ] **Step 2–4:** FAIL → implement → PASS. **Step 5:** Commit.

### Task 11: Full datasets (NL train/test, Himalaya) and model panel

**Files:**
- Modify: `configs/v1.yaml` (Himalaya region block), `sightline/fetch.py` (if Sentinel-2 path needs fixes)
- Create: `scripts/run_panel.sh`, `configs/models.yaml` (hf_id, precision, vLLM args, sampling)

- [ ] **Step 1:** Fetch Copernicus N30 E079 + cloud-free Sentinel-2 (Oct–Nov) for the Chamoli bbox; build Himalaya patches (30 m, ~15 km).
- [ ] **Step 2:** Build `nl_test` (~600 scenes), `him_test` (~300 scenes), `train` (~5,000 scenes, JPEG); check `build_log.json` disagreement and shortfall numbers; build `core1k`.
- [ ] **Step 3:** Panel, one model at a time (disk check before each; stop and report if < 5 GB would remain): Qwen3-VL-8B-Instruct, Qwen3-VL-8B-Thinking, Qwen3-VL-2B/4B-Instruct, Qwen3.5-9B, Qwen3.8-27B (4-bit), InternVL3.5-8B, GLM-4.6V-Flash, MiMo-VL-7B-RL-2508, Molmo2-O-7B, Nemotron-Nano-12B-v2-VL, Mistral-Small-3.2-24B (4-bit), Gemma-4-26B-A4B (4-bit), Gemma-4-31B (4-bit); then further Qwen variants (Qwen3.6-27B, Qwen3-VL-32B/30B-A3B 4-bit) while disk allows. Each: `nl_test` + `him_test` (Core-1k only for slow models).
- [ ] **Step 4:** Blind run (no image) for 2 models; text variant for all.

### Task 12: Fine-tune

**Files:**
- Create: `finetune/make_sft.py`, `finetune/train.py`, `tests/test_make_sft.py`

**Interfaces:**
- Produces: `make_sft(items_jsonl, out_jsonl)` → chat records with image + question → `reason + "\nAnswer: ..."`; `reason_text(item) -> str` from solver facts (blocker type, fraction along the line, metres above/below the line); `finetune/train.py --base Qwen/Qwen3-VL-8B-Instruct --data ... --out runs/ft/...` (TRL SFTTrainer, LoRA r=16 α=32, lr 1e-4, 1 epoch, grad checkpointing, bf16; `--qlora` flag for 4-bit).

- [ ] **Step 1: Failing test** `test_reason_matches_answer` (reason says "clear" iff answer yes), `test_no_test_tiles` (train records contain no test tile ids).
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5:** Install `.venv-train`; 50-step smoke run; then full run in tmux overnight; checkpoint every 500 steps.
- [ ] **Step 6:** Serve base + LoRA in vLLM; evaluate on `nl_test`, `him_test`.

### Task 13: Human baseline page

**Files:**
- Create: `sightline/human.py`

- [ ] **Step 1:** Gradio app: shows 150 stratified items (fixed seed) one by one, records answer + time to `results/human/<name>.jsonl`; no answers shown. Launch on hydra port 7860 in tmux; give the user the SSH tunnel command.

### Task 14: Report and submission

**Files:**
- Create: `sightline/report.py`, `README.md`, `DATASET_CARD.md`

- [ ] **Step 1:** Charts: θ curve (headline), leaderboard, ego-bias, twins/consistency, image vs text, difficulty map, fine-tune before/after, human vs models; gallery (camera view, drone's-eye view, height profile with blocker) → `site/index.html`.
- [ ] **Step 2:** README mapped to judging criteria (weights), one-command rebuild (`make all`), limitations, licences/attributions (AHN CC0, PDOK CC BY 4.0, Copernicus, Sentinel-2).
- [ ] **Step 3:** Rebuild-from-scratch check on a 50-scene config in a fresh clone.
- [ ] **Step 4:** 3-minute video script for the user; submit.
- [ ] **Stretch (only if time):** LLM incident briefs with read-back (two local model families), Fresnel T5 at scale, GRPO.
