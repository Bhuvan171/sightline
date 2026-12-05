# SightLine v1: Design

*TerrainSight, Innodata AI Hackathon 2026, Track 2 (Visual Task Factory). Written 2 Dec 2026. Deadline 6 Dec 2026, 23:59 IST.*
*Source brief: `TerrainSight_Brief.md` (repo root). This doc covers SightLine only.*

## 1. Intent

Build SightLine end to end: a factory that makes drone line-of-sight questions over real terrain, with every answer computed exactly by geometry, plus a benchmark run showing where open vision-language models fail and why.

"One really good benchmark" means: SightLine is airtight (provably correct, answerable, shortcut-free) and produces one striking, well-evidenced result. The fine-tuned model is a supporting result, not the headline.

**Headline we are aiming for (a hypothesis to measure, not a promise):** accuracy vs the angle between camera and drone. As the drone moves to the far side of the scene, models slide toward or below chance because they answer what the camera sees. Humans, and the same model given a text height profile, stay high. A fine-tune on our data closes much of the gap on unseen terrain.

**Judging weights** (event page): Working implementation 25, Accuracy & validation 25, Meaningful variation 20, Originality & engineering 15, Practical impact & clarity 15. Every design choice below serves one of these.

## 2. Goals, non-goals, anti-goals

**Goals**
- One command regenerates the dataset from seeds and public data, validates it, runs models, and builds the report.
- Every answer computed by three independent methods that must agree.
- Every kept item is answerable from the picture (margin rules + human baseline).
- Shortcuts (camera answer, nearest target, altitude, text-only) score at chance by construction.
- Difficulty settings with measured effect sizes.
- Open-model panel from many families, run locally on hydra.
- Fine-tuned Qwen3-VL-8B evaluated on held-out NL tiles and an unseen Himalayan region.

**Non-goals (before 6 Dec)**
- WaterPath, RisingWater, CutOff (pitched as roadmap on the same engine).
- Paid API models (no API access). Code stays OpenAI-API compatible so they can be added later.
- Blender / path tracing.

**Anti-goals (failure even if it "works")**
- Items whose answer cannot be read from the image.
- Any answer decided or edited by a model or a person.
- Answer leaked through question wording or answer position.
- Test tiles, or anything near them, leaking into training data.

## 3. Constraints

- hydra: A100 80 GB shared; 32–39 GB usually free. Keep our GPU use within what is free.
- Disk: 178 GB free on a 99%-full drive. Models + env + data ≈ 210 GB, so the last-resort rule is: when free space < 20 GB, delete an already-evaluated 4-bit model.
- Python 3.10 system; we use a project `uv` venv. Headless GL via NVIDIA EGL (present).
- All data sources reachable from hydra: PDOK AHN4 DSM/DTM 0.5 m (ATOM downloads), PDOK aerial photos (WMS, 2016–2026), 3D BAG, Copernicus GLO-30 (AWS), Sentinel-2 L2A (Earth Search STAC).
- About 90 hours of wall time.

## 4. Approaches considered

| Approach | Trade-off | Decision |
|---|---|---|
| **A. Aerial photo draped on the real height map, GPU-rendered oblique views (pyrender + EGL), plus a top-down map variant** | Looks like a real drone photo; the rendered mesh is the exact surface the solvers use; moderate render-stack risk | **Chosen** |
| B. Stylised hillshade / contour maps only | Easiest and very legible, but reads as a map quiz and has no camera-vs-drone viewpoint gap | Kept as the top-down variant only |
| C. Blender path tracing | Prettiest; too slow and risky for 4 days | Dropped |

Fine-tuning approach: SFT with short solver-written reasons (chosen) vs answer-only SFT (ablation if time) vs GRPO with the solver as reward (stretch only).

## 5. Data

| Use | Source | Notes |
|---|---|---|
| NL terrain | AHN4 DSM 0.5 m (surface incl. buildings, trees) + DTM 0.5 m (bare ground), PDOK ATOM, CC0 | South Limburg, Geul valley (Valkenburg, Gulpen, Epen, Vaals): real relief, villages, July 2021 flood area. ~8 tiles. |
| NL texture | PDOK aerial photo WMS (`20xx_ortho25` or `orthoHR`), CC BY 4.0 | Use the year closest to the tile's AHN4 flight so buildings match. |
| Held-out terrain | Copernicus GLO-30 DSM (30 m), free licence | Chamoli district, Uttarakhand (Rishiganga / Dhauliganga, Feb 2021 disaster). Tile N30 E079. |
| Held-out texture | Sentinel-2 L2A true colour (10 m), cloud-free post-monsoon scene | Via Earth Search STAC, COG window reads. |
| Optional | 3D BAG building footprints | Only for naming blockers ("building" vs "trees"); DSM−DTM is the fallback. |

**Grids.** NL: resample 0.5 m to a **1 m grid** (mean of 2×2). Patch = 2048×2048 cells (~2 km). Himalaya: native 30 m in UTM 44N, patch ~ 512×512 cells (~15 km). DSM no-data (water) filled from DTM, then nearest-neighbour. Coordinates: RD New (EPSG:28992) for NL, EPSG:32644 for Himalaya.

**Splits (spatial).** NL tiles split by tile: ~6 train tiles, 2 test tiles, with no patch crossing a split. The Himalayan region is test only.

## 6. Scene

One JSON per scene, fully determined by `(tile, patch, seed)`:
- **Targets A–D**: on bare ground (DSM − DTM < 0.3 m), at least 4 m from any obstacle cell (DSM − DTM > 2 m), within 150–700 m of the scene centre (NL), sighting point 1.5 m above ground.
- **Drone D**: ground position 300–1500 m from the target centroid (NL), at azimuth φ_d; altitude 30–120 m above the DTM (120 m = EU open-category limit). The drone must itself be visible from the camera.
- **Camera**: azimuth φ_c, pitch 25–55° down, 60° horizontal FOV, distance chosen so every marker is inside the frame with a margin. Image 1024×768.
- **Camera–drone angle** θ = |φ_c − φ_d| wrapped to [0°, 180°], both azimuths measured from the target centroid.
- Himalaya scales distances ×~6 (targets within 1–4 km, drone 2–10 km away, altitude 50–300 m AGL).

## 7. Ground truth (the solvers)

All solvers use **the same surface**: the 1 m grid triangulated with a fixed diagonal per cell, which is also the mesh we render. Earth curvature with refraction is applied (k = 0.13, R_eff = R/(1−k)); it is ~0.3 m at 2 km and ~15 m at 15 km.

**Solver A — exact grid walk (primary).** Walk the cells crossed by the drone→target line (DDA), evaluating the surface at every crossing of a cell edge and of a cell diagonal. Along the line the surface is piecewise linear, so these breakpoints are exact (no sample step can skip a thin peak). Outputs per (observer, target):
- `visible` at the given drone height;
- **critical altitude h\*** = the lowest drone height (above DTM) at which the target is visible: `zD* = max_s [ z_t + (z(s) − z_t)/s ]` over breakpoints, s = fraction of the way from target (0) to drone (1). Exact for the same reason (linear-fractional per segment). Visibility is monotone in altitude, so `visible ⇔ h > h*`;
- **blocking point** (argmax) and its type (terrain / building / trees from DSM−DTM and optional 3D BAG);
- clearance profile (used for Fresnel and the text variant).

**Solver B — mesh ray-cast.** Open3D `RaycastingScene` on the exact rendered mesh: cast from target to drone, blocked if a hit lies before the drone.

**Solver C — render from the drone.** Render depth from the drone position looking at the target; visible if the target's pixel depth is not covered (with a small tolerance). Gives the drone's-eye image for the demo too.

**Agreement rule.** Keep an item only if A, B and C agree on every target it uses. Log and report the disagreement rate before filtering. Optional outside reference: GDAL viewshed agreement on a sample.

**Camera visibility** of each target is computed by Solver A from the camera position (plus the camera depth buffer as a check).

**Fresnel (hard tier).** First Fresnel radius r(s) = sqrt(λ·d1·d2/D); a 2.4 GHz link (λ = 0.125 m) is "clear" if clearance ≥ 0.6·r everywhere, "LOS but Fresnel-obstructed" if visible but not clear, else "blocked".

**Property tests** (pytest + hypothesis): symmetry (A→B = B→A), monotone in altitude, flat ground always visible, an inserted wall always blocks, translation invariance, A = B = C on random synthetic surfaces.

## 8. Answerability and validity rules

- **Altitude margin** |h − h\*| ≥ 5 m. Tiers: hard 5–15 m, medium 15–40 m, easy > 40 m (calibrate on the first 200 items; record the final numbers).
- **Obstacle distance**: blocking point ≥ 4 m from the target.
- **Legibility**: every marker in frame with ≥ 24 px margin; label boxes don't overlap; drone visible from camera; marker min size. Automated.
- **Balanced factorial (T1)**: within each cell of {θ bin (0–45, 45–90, 90–135, 135–180) × margin tier}, cross drone-visible × camera-visible 2×2 in equal counts. Distance-to-drone and drone altitude balanced across yes/no so "near = visible" and "high = visible" heuristics sit at chance.
- **Answer position**: letters/options uniformly distributed.
- **Human baseline**: 150 stratified items, 2–3 people, simple web page (Gradio).
- **Shortcut tests**: random, majority, "camera answer", "nearest is visible", "highest altitude", blind (no image) model, and a text-only classifier trained on the questions with k-fold (Brown et al. 2025 test-set stress test). All should be ≈ chance.

## 9. Image

- **Oblique view** (pyrender, EGL): aerial photo texture on the mesh, extra Lambertian sun shading multiplied in so relief reads, light distance haze.
- **Overlay** (2D, PIL, depth-tested against the render's depth buffer):
  - Drone: icon + label "D", dashed drop line to its ground spot (depth-tested), ground ring.
  - Targets: pins whose stems are depth-tested (they disappear behind hills), label heads always drawn (letter in a high-contrast circle).
  - Relay points P1–P4, team T, base H for T3.
- **Variants**: `oblique` (default), `topdown` (photo + hillshade + 10 m contours, NumPy only), `both` (two images), `text` (height-profile table, no image).

## 10. Questions

Templates, plain English, ending with an exact answer format line (`Answer: ...`).

| ID | Question | Answer | Chance |
|---|---|---|---|
| T1 | Can drone D (at h m above ground) see target X? | yes / no | 50% |
| T2 | Which of targets A–D can drone D see? | exact set | low |
| T3 | Which hover point P1–P4 (all at h m) can see both team T and base H? | exactly one | 25% |
| T4 | Lowest of 30/60/90/120 m at which D sees X, or none | one of 5 | 20% |
| T5 | Is the 2.4 GHz link from D to X clear / LOS but Fresnel-blocked / blocked? | one of 3 | 33% |

**Probes**
- **Twins**: (a) altitude twin: h = h\* − δ vs h\* + δ (δ = tier margin), image differs only in drone height; (b) target shift ≤ 30 m across an occluder edge; (c) add a building on the line. Pair accuracy reported.
- **Symmetry**: "Can a person at X see drone D?" must equal T1.
- **Altitude ladder**: T1 at 30/60/90/120 m for the same pair; non-monotone answers are physics violations.

**Text variant**: the same T1 item as a table of ground height along the drone→target line (max per 25 m bin, which is exact enough given margins), plus drone and target heights. Isolates reasoning from perception.

## 11. Item record

One JSONL line per item: `id, split, region, tile, scene_seed, variant, qtype, question, choices, answer, image_paths, camera{pos, az, pitch, fov}, drone{xy, agl}, targets[{label, xy, drone_vis, cam_vis, h_star, margin, blocker{xy, type, frac}}], knobs{theta, margin_tier, dist, alt, n_occluders, view}, twin_of, probe_group, checks{solverA, solverB, solverC, legibility}`. Images PNG for test, JPEG q92 for train.

## 12. Sizes

| Split | Scenes | Items (approx.) |
|---|---|---|
| Train (NL train tiles) | ~5,000 | ~20,000 |
| NL-test (held-out tiles) | ~600 | 2,000–3,000 incl. probes |
| Himalaya-test | ~300 | ~1,000 |
| Core-1k (fixed subset of the two tests) | — | 1,000 (for slow models) |

## 13. Evaluation

**Serving**: vLLM, OpenAI-compatible server, one shared harness. Greedy decoding for instruct models; model-card sampling settings for thinking models, max 4,096 new tokens. Answers parsed from the final `Answer:` line; unparseable = wrong, rate reported.

**Model panel** (ungated, open, fits ~32 GB):

| Family | Model | Precision |
|---|---|---|
| Google | Gemma 4 31B, Gemma 4 26B-A4B | 4-bit |
| Mistral | Mistral Small 3.2 24B | 4-bit |
| Zhipu | GLM-4.6V-Flash (10B) | bf16 |
| Xiaomi | MiMo-VL-7B-RL-2508 | bf16 |
| Ai2 | Molmo2-O-7B (OLMo backbone) | bf16 |
| NVIDIA | Nemotron Nano 12B v2 VL | FP8 / bf16 |
| Shanghai AI Lab | InternVL3.5-8B | bf16 |
| Qwen | Qwen3-VL-8B Instruct + Thinking, Qwen3.8-27B | bf16 / 4-bit |
| Ours | Qwen3-VL-8B + SightLine LoRA | bf16 |

Quantized models are labelled as such on every chart.

**Metrics** (95% bootstrap CIs, resampled by scene):
- Accuracy and chance-corrected accuracy per qtype, variant, tier, θ bin, region.
- **Egocentric error**: on items where camera and drone disagree, the share of answers matching the camera; plus the agree-vs-conflict accuracy gap; plus a logistic fit `says_visible ~ drone_truth + cam_truth` (skill vs camera-bias coefficients).
- Twin pair accuracy and answer-flip rate.
- Consistency violations (ladder, symmetry).
- Image vs text gap.
- **Difficulty map**: logistic regression of correctness on each knob (θ, margin, distance, altitude, occluders, view) → per-knob effect size. This is the "meaningful variation" evidence.

**Outputs**: θ curve (headline), leaderboard, ego-bias chart, twin/consistency table, image-vs-text, difficulty map, fine-tune before/after, gallery (camera view, drone's-eye view, height profile with the blocker), human baseline.

## 14. Fine-tuning

- Base: Qwen3-VL-8B-Instruct (Qwen3.5-9B only if its training path works first time).
- LoRA r=16, α=32 on LLM linear layers, vision tower frozen; bf16 if GPU allows, else 4-bit QLoRA. TRL SFTTrainer + PEFT. ~1 epoch on ~20k train items.
- Target text: a short solver-written reason, then the answer. Example: "The line to B crosses the wooded ridge about 60% of the way; the ridge is about 18 m above the line. Answer: no".
- Eval through vLLM with the LoRA adapter, on NL-test and Himalaya-test.
- Stretch: GRPO with Solver A as reward.

## 15. Repo layout

```
sightline/
  fetch.py        # AHN4, aerial photos, Copernicus, Sentinel-2
  terrain.py      # patches: DSM, DTM, texture, transforms
  los.py          # Solver A, Fresnel, curvature
  raycast.py      # Solver B (Open3D)
  render.py       # oblique, top-down, drone-eye depth (Solver C), overlay
  scene.py        # sampler + balancing
  items.py        # questions, twins, probes, text variant
  validate.py     # agreement, margins, legibility
  build.py        # end-to-end dataset build from a config
  evaluate.py     # vLLM/OpenAI harness, parsing
  metrics.py      # metrics, CIs, regressions
  report.py       # charts + static HTML site
  human.py        # human-baseline web page
finetune/train.py
configs/          # v1.yaml etc.
tests/            # solver property tests, render checks
```

Code stays simple and readable; no frameworks beyond what each step needs.

## 16. Schedule (IST)

| Day | Work | Gate |
|---|---|---|
| 3 Dec | Env; fetch tiles + aerial photos; Solvers A, B + tests; renderer + overlay; sampler; T1, T2 | 200 items end to end, scored on Qwen3-VL-8B |
| 4 Dec | Solver C + validation; balanced sampler; probes; text variant; T3–T5; all splits incl. Himalaya; model panel; fine-tune overnight | All splits built; panel half done |
| 5 Dec | Human baseline; shortcut baselines; analysis; report site; fine-tune eval; LLM briefs if time | Report site draft |
| 6 Dec | Freeze; rebuild-from-scratch check; README mapped to criteria; dataset card; 3-min video; submit ~18:00 | Submitted |

**Cut lines**: behind at noon 4 Dec → drop T5, T3. Fine-tune not started by 5 Dec morning → small run only.

## 17. Calls made by the builder (not by the user)

1 m grid; 1024×768 images; target sighting height 1.5 m; drone altitude 30–120 m above DTM; altitude-margin tiers (to calibrate); drone must be visible from the camera; pyrender + EGL; Open3D for ray casting; TRL for fine-tuning; Gradio for the human page; JSONL item format; Chamoli as the Himalayan region.

## 18. Left to the builder

Exact AHN4 tile IDs (from the tile index); exact Sentinel-2 scene; 4-bit checkpoint choice per model; vLLM flags per model; prompt wording details.
