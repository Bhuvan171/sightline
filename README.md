# SightLine — can AI tell what a drone can see?

**TerrainSight · Innodata AI Hackathon 2026 · Track 2 (Visual Task Factory)**

SightLine is a task factory and benchmark. It renders drone-style views of **real terrain** (AHN4 laser heights of
South Limburg, Netherlands, and Copernicus GLO-30 of Chamoli, Uttarakhand) and asks vision-language models
questions like *"can the drone see the person at target B?"*. The picture is taken from the **camera**; the
question is about what the **drone** can see. Every answer is computed exactly with geometry, three independent
ways, before any model sees the picture.

> Two benchmarks, one task factory. Results, charts and examples:
> - **SightLine** (drone line of sight over real terrain): `site/index.html` (`make report`)
> - **SightLine SAR** (find early forest fires in top-down aerial photos): `site/sar.html` (`make sar-report`)
>
> Open them through a local server: `python3 -m http.server 7860 --directory site`.

## Why it matters

Vision models are being proposed as the eyes of drones and emergency teams: placing radio-relay drones over
flood valleys, keeping a drone in the pilot's line of sight, siting fire-watch cameras. All of these need
*line-of-sight from somewhere other than the camera*. No benchmark tests that over real terrain with exact answers.

## Results

We tested 16 open-weight vision-language models plus our two fine-tunes. They come from 8 families (Qwen, Gemma, GLM, InternVL, MiMo, Mistral, Molmo, Nemotron), range from 2B to 32B parameters, and 5 of them reason before answering. Every model runs locally with vLLM; no API models are used. Every model answers the same yes/no questions ("can the drone see the person at B?" from the drone-style view): 266 in the Netherlands and 480 in the Himalaya. Ranges are 95% intervals from resampling scenes.

1. **No model clearly beats a rule that never looks at the picture.** The rule "a higher drone sees more" answers
   yes when the drone is above the median height and scores 59.8%. The best model, Qwen3.8-27B with reasoning, gets
   61.7% (56.0–67.5), and Qwen3-VL-32B gets 59.0%.
2. **Most models lean on drone height.** The rule is wrong on 107 of the 266 questions. On those, most models are at
   chance or below. Qwen3.8-27B, the top scorer, gets 48.6%: its lead comes from the height cue.
   **Qwen3-VL-32B is the one exception.** It gets 60.7% on those questions, and on the full Netherlands set it is
   right on 61.8% (59–66) of the 969 questions where the rule fails.
3. **Models say yes.** When a hill or building blocks the line, the median model still says "yes" 82% of the time.
4. **They can reason but cannot see.** Given the exact ground heights along the line as text (80 questions),
   Gemma-4-31B is right 100% of the time and Qwen3.8-27B 98.8%. From the photo of the same terrain they get 57.5%
   and 61.7%. The failure is in perception, not geometry.
5. **Size helps only at the top.** Qwen3-VL at 2B, 4B and 8B scores 50–52% and says yes to 95–100% of blocked
   views. The 30B mixture-of-experts model (3B active) scores 54.5%, and the 32B dense model 59.0%.
6. **Reasoning does not help by itself.** Qwen3-VL-8B-Thinking gets 48.9%, against 50.0% for the same model without
   reasoning. Qwen3.5-9B gets 46.6%.
7. **Fine-tuning on our data raises the score, mostly by teaching the height cue.** A LoRA fine-tune of Qwen3-VL-8B
   goes from 49.4% to 64.8% on the full Netherlands test set (2,386 questions from tiles it never saw). That is
   above the height rule's 59.4% on the same questions. Where the rule is wrong, though, it is at chance (48.5%).
8. **The Himalaya is unsolved.** No model, rule or fine-tune is clearly above chance there: no 95% interval lies
   above 50%. Mixing Himalayan training items into the fine-tune changes nothing (50.1%; it then says yes 99.7%
   of the time).

Shared drone-view yes/no questions; ranges are 95% intervals from resampling scenes. Rules are in italics.
Reasoning models answered only this shared subset; the others also answered the full core sets.

| Model | Netherlands % (95% CI) | Himalaya % (95% CI) | Where the height rule is wrong % | Height table as text % | Says yes when blocked % |
|---|---|---|---|---|---|
| Qwen3.8-27B-INT4 (reasoning) | 61.7 (56.0–67.5) | 50.0 (45.3–54.3) | 48.6 | 98.8 | 54.9 |
| *Rule: a higher drone sees more* | 59.8 (53.9–66.0) | 51.7 (47.4–56.0) | – | – | 40.6 |
| Qwen3-VL-32B-Instruct-FP8 | 59.0 (53.0–64.4) | 51.2 (46.7–55.9) | 60.7 | 77.5 | 71.4 |
| gemma-4-31B-it-AWQ-4bit | 57.5 (51.8–63.1) | 50.6 (46.0–55.0) | 51.4 | 100.0 | 33.1 |
| Qwen3-VL-8B-Instruct + our LoRA (NL) | 57.5 (51.5–63.7) | 52.1 (47.9–56.3) | 42.1 | 62.5 | 68.4 |
| Qwen3-VL-8B-Instruct + our LoRA (NL + Himalaya) | 56.4 (50.4–62.6) | 50.0 (46.0–54.3) | 36.4 | 62.5 | 75.2 |
| Qwen3-VL-30B-A3B-Instruct-FP8 | 54.5 (48.5–60.1) | 54.0 (49.6–58.5) | 48.6 | 70.0 | 69.9 |
| Molmo2-O-7B | 52.3 (46.3–58.0) | 49.4 (45.2–53.9) | 50.5 | 67.5 | 78.2 |
| *Rule: the nearer target is visible* | 51.9 (46.1–57.7) | 49.8 (45.6–54.0) | – | – | 46.6 |
| gemma-4-26B-A4B-it-AWQ-4bit | 51.9 (45.9–57.7) | 51.5 (47.1–55.6) | 53.3 | 98.8 | 18.0 |
| MiMo-VL-7B-RL-2508 (reasoning) | 51.9 (46.0–58.1) | 50.2 (45.7–54.9) | 54.2 | 86.2 | 94.0 |
| Mistral-Small-3.2-24B-Instruct-2506-awq-sym | 51.9 (45.8–57.9) | 49.2 (45.0–53.7) | 54.2 | 75.0 | 94.0 |
| Qwen3-VL-4B-Instruct | 51.9 (45.9–58.0) | 51.0 (47.0–55.7) | 54.2 | 48.8 | 95.5 |
| *Rule: random* | 50.4 (44.4–56.7) | 50.0 (45.5–54.5) | – | – | 47.4 |
| GLM-4.6V-Flash (reasoning) | 50.4 (44.4–56.4) | 51.7 (47.4–55.9) | 49.5 | 87.5 | 99.2 |
| *Rule: copy what the camera sees* | 50.0 (44.2–55.8) | 50.0 (46.1–54.0) | – | – | 90.2 |
| *Rule: always the majority answer* | 50.0 (44.0–56.1) | 50.0 (45.6–54.1) | – | – | 100.0 |
| InternVL3_5-8B | 50.0 (44.0–56.1) | 49.2 (45.0–53.6) | 49.5 | 66.2 | 100.0 |
| Qwen3-VL-2B-Instruct | 50.0 (44.0–56.1) | 49.4 (45.4–53.8) | 49.5 | 52.5 | 100.0 |
| Qwen3-VL-8B-Instruct | 50.0 (43.9–56.3) | 48.3 (44.3–52.6) | 49.5 | 51.2 | 97.7 |
| Qwen3-VL-8B-Thinking (reasoning) | 48.9 (43.2–54.9) | 50.6 (46.8–54.9) | 48.6 | 56.2 | 99.2 |
| NVIDIA-Nemotron-Nano-12B-v2-VL-FP8 | 46.6 (41.3–52.9) | 50.0 (46.0–54.6) | 46.7 | 52.5 | 86.5 |
| Qwen3.5-9B (reasoning) | 46.6 (40.8–52.2) | 38.3 (34.2–42.5) | 46.7 | 98.8 | 67.7 |


The site (`make report` → `site/index.html`) shows the same results interactively:
- a step-by-step demo of how a model is scored;
- a leaderboard with a per-model breakdown;
- a browser for every question, with each model's answer and reasoning;
- charts: where the height rule fails, model size, camera–drone angle, picture evidence (pixels),
  consistency probes and difficulty factors.

## What is in a task

| Question type | Example | Answer |
|---|---|---|
| T1 yes/no | Can the drone (hovering 60 m up) see the person at target B? | yes / no |
| T2 which targets | Which of A, B, C, D can the drone see? | exact set |
| T4 lowest height | Lowest of 30/60/90/120 m at which it sees B? | one height or none |
| Twins | Same scene, drone just below vs just above the height it needs | opposite answers |
| Ladders | Same pair at 30/60/90/120 m | must never go from seen to not seen |
| Two-way | "Can the person at B see the drone?" | must equal T1 |
| Height table | The exact ground profile along the line, as text (no image) | separates seeing from reasoning |

Views: oblique drone-style render (aerial photo draped on the height map) or a top-down map with contours.

**Visibility rule (stated in every question):** the line must pass above the ground and buildings; trees do not
count. Trees stay visible in the photo texture but are not part of the surface — the rendered mesh is exactly
the surface the solvers use.

## How every answer is made and checked

1. **One surface.** AHN4 DTM (bare ground, 0.5 m → 1 m) plus BAG building footprints raised to the AHN4 DSM.
   Triangulated with a fixed diagonal per cell; the same mesh is rendered and solved.
2. **Solver A — exact grid walk** (`sightline/los.py`). Along a straight line the triangulated surface is
   piecewise linear; checking every crossing of a grid line or cell diagonal is exact — no sampling step can
   skip a peak. Includes earth curvature with refraction (k = 0.13). Also gives the *critical height*: the lowest
   drone height that sees the target.
3. **Solver B — mesh ray cast** (`sightline/raycast.py`, Open3D BVH) on the same mesh.
4. **Solver C — rendered depth** (`sightline/render.py`): render from the drone looking at the target and test
   the target's pixel.
5. An item is kept only if A, B and C agree, the drone height is ≥ 5 m (15 m Himalaya) from the critical height,
   and the deciding point is ≥ 25 m (90 m) from the person. Disagreement before filtering: under 0.01 % (v2 build logs).
6. **The picture must show the answer (legibility).** At the deciding point the sight line must pass above the
   surface, or be cut by it, by ≥ 5 m (30 m Himalaya) **and** ≥ 8 pixels in the image. This applies to yes and
   no alike, and to every height used by the T4 and twin questions. The gap is exact:
   `block_frac × (drone height − critical height)` (`sightline/scene.py: evidence`).
7. Property tests: symmetry, monotone in altitude, flat ground always visible, walls always block, thin peaks
   never missed, curvature and Fresnel values against hand calculations (`tests/`).

## What our own checks caught (v1 → v2)

v1 kept items by *altitude* margin (≥ 5 m between the drone height and the height it needs). Every model we
ran scored at chance on the Netherlands set, so we measured how much of each answer the picture actually shows.
In v1, 95 % of the Netherlands "no" items were decided by a bump only ~2–3 m above the sight line, about 76 m in
front of the person: **about 2 pixels** in the image. A drone 50 m up and 850 m away sees a person at a grazing
angle of ~3°, so any field crown or house near the person cuts the line, and a 2 m bump near the person becomes
a 24 m altitude margin. The answers were geometrically right but not visible. v2 adds the legibility rule
above, a target sampler that looks for legible targets, and the gap in pixels as a measured difficulty knob
(`knobs.gap_px`). v1 results are kept in `results/v1/` for the record and are not used in the report.

## How shortcuts are removed

Within each camera–drone angle bin, near/far half and camera-visibility group, yes and no are equal. So:

| Shortcut (Netherlands yes/no, shared questions) | Accuracy |
|---|---|
| Copy what the camera sees | 50.0 % |
| "The nearer target is visible" | 51.9 % |
| Always the majority answer | 50.0 % |
| Random | 50.4 % |
| Text-only classifier on the question (5-fold by scene, all yes/no items) | 58.8 % (Himalaya 53.3 %) |
| "A higher drone sees more" (a real physical cue) | 59.8 % — the bar models must beat |

The last two are the same cue. The question states the drone's height, and a higher drone really does see more,
so this is physics rather than a leak. We keep it and report it as the bar a model must beat by looking at the
picture.

## Splits

| Split | Source | Scenes |
|---|---|---|
| train | 13 AHN4 patches (3 km) from 9 tiles | 2,508 |
| nl_test | 2 patches from tiles never used for training (Epen, Vaals: Geul valley, July 2021 floods) | 1,008 |
| him_test | 3 Copernicus/Sentinel-2 patches, Chamoli (Feb 2021 disaster area), never trained on | 300 |
| him_train | 4 patches elsewhere in the Himalaya (Uttarkashi, Tehri, Pithoragarh, Karnali); only the mixed fine-tune uses it | 1,000 |

`core.jsonl` in each test split is the fixed subset every model is scored on (Netherlands 4,457 items, Himalaya
2,492). Reasoning models, which are slow, answer `core_small.jsonl` (486 / 700). The leaderboard uses the
drone-view yes/no questions in `core_small`, so every model is compared on the same questions.

## Reproduce

```bash
# main environment (Python 3.10): data, solvers, rendering, scoring, report
uv venv .venv -p 3.10 && uv pip install -p .venv/bin/python -e . && uv pip install -p .venv/bin/python --no-deps pyrender==0.1.45
# serving (Python 3.12): vllm==0.34.0 · fine-tuning (Python 3.12): torch 2.13, transformers 5.25, peft 0.22, bitsandbytes 0.50
uv venv .venv-vllm -p 3.12 && uv pip install -p .venv-vllm/bin/python vllm==0.34.0
uv venv .venv-train -p 3.12 && uv pip install -p .venv-train/bin/python torch transformers peft bitsandbytes accelerate pillow
export PYOPENGL_PLATFORM=egl

python -m sightline.prepare --region nl          # AHN4 tiles, aerial photos, BAG -> data/patches/nl
python -m sightline.prepare --region himalaya    # Copernicus + Sentinel-2      -> data/patches/himalaya
python -m sightline.build --config configs/v2.yaml --split nl_test  --out data/v2 --workers 14
python -m sightline.build --config configs/v2.yaml --split him_test --out data/v2 --workers 6
python -m sightline.build --config configs/v2.yaml --split train    --out data/v2 --limit 2500 --workers 16
scripts/v2_pipeline.sh     # core sets, rule baselines, model panel (scripts/panel_loop.sh), SFT data, LoRA, scoring
scripts/mix_pipeline.sh    # Himalayan training split, mixed LoRA, scored on both test sets
make report                # -> site/index.html
make test                  # 71 tests
```

Models are listed in `configs/models.yaml`. `scripts/serve.sh` serves each one locally with vLLM and
`sightline/evaluate.py` sends it the questions. The `openai` package is used only as the client for that local
server; no hosted model is used. Everything is seeded. Each split's build log
(`data/v2/<split>/build_log.json`) records every dropped scene and why.

## Fine-tuning

`finetune/make_sft.py` turns training items into answers with a short solver-written reason ("to see B the drone
must be higher than about 85 m because of the rising ground 60 % of the way; at 40 m it is below that").
`finetune/train.py` trains a LoRA on Qwen3-VL-8B. It is scored on the unseen Netherlands tiles and the unseen
Himalayan region.

| Model (all drone-view yes/no items) | Netherlands (2,386) | … where the height rule is wrong (969) | Himalaya (902) |
|---|---|---|---|
| *Rule: a higher drone sees more* | 59.4 % | 0 % | 51.8 % |
| Qwen3-VL-8B, before fine-tuning | 49.4 % | 54.5 % | 49.8 % |
| + LoRA on Netherlands training items | **64.8 %** | 48.5 % | 51.0 % |
| + LoRA on Netherlands + Himalaya training items | 62.1 % | 44.9 % | 50.1 % |
| Qwen3-VL-32B, for comparison | 56.6 % | **61.8 %** | 48.2 % |

The fine-tune beats the height rule overall but is at chance where the rule fails: it learned mostly "higher sees
more", plus a little from the picture.

`scripts/mix_pipeline.sh` builds the Himalayan training split, trains the mixed LoRA and scores it.

## Data licences

AHN4 (CC0, Rijkswaterstaat/PDOK) · PDOK aerial photos 2020 (CC BY 4.0) · BAG (CC0, Kadaster/PDOK) ·
Copernicus DEM GLO-30 (© DLR/Airbus, free licence) · Sentinel-2 (Copernicus, free and open).

## Limitations

- Trees are excluded by rule; real visibility through foliage is out of scope.
- Buildings are BAG footprints at their AHN4 roof height: new buildings missing from BAG are treated as ground
  (consistently in solvers and render).
- The oblique view hides some targets' feet; label heads are always drawn so every target can be located.
- Models are open-weight models run locally; quantised models are labelled as such.
- The shared leaderboard set is small (266 Netherlands questions), so 95% intervals are about ±6 points.
  Reasoning models were scored on that set only, because they are slow.
- No human baseline was collected.

## SightLine SAR: early forest-fire detection from the air

A second, complementary benchmark from the same factory. Real 8 cm/px PDOK aerial photos of Dutch woodland
(`configs/sar.yaml`) get small synthetic fires composited in: **active** flames or **smoldering** burn spots, with
smoke drifting downwind. Each fire sits next to look-alike decoys: **mist** wisps, **orange autumn foliage** and
**dark clearings**. Scenes are taken at 60, 100 or 160 m, with or without partial occlusion and dusk haze, on a
0–100 map grid. Every fire's position is known exactly, because the generator placed it.

- **S1, presence:** are any fires visible? (yes / no; every tile with fire has an empty twin)
- **S2, localization:** list each fire's origin as (x, y) on the 0–100 grid, or `none`. Graded by one-to-one
  Hungarian matching within ±6 (strict) and ±10 (relaxed) grid units
- **S3, counting:** how many distinct fires (0–3)

```bash
make sar-build                        # 60 scenes = 180 questions (S1/S2/S3)
.venv/bin/python scripts/sar_panel.py --include-lora   # score every model on disk, then baselines + site/sar.html
```

### SAR results (60 scenes, 180 questions; 30 with fire, 30 without)

| Model | S2 F1 @±6 | S2 F1 @±10 | S2 recall @±6 | S1 acc | Empty-tile FPR | S3 MAE | Twin pair both right | Cross-task consistency |
|---|---|---|---|---|---|---|---|---|
| *baseline-majority* | 50.0 | 50.0 | 50.0 | 50.0 | 0.0 | 0.82 | 0.0 | 100.0 |
| gemma-4-26b-a4b | 44.3 | 44.3 | 47.2 | 56.7 | 10.0 | 0.93 | 0.0 | 65.0 |
| qwen3-vl-8b | 33.0 | 37.9 | 38.1 | 65.0 | 50.0 | 1.17 | 28.6 | 56.7 |
| *baseline-blob* | 31.7 | 32.5 | 31.7 | 48.3 | 36.7 | 0.85 | 0.0 | 100.0 |
| *baseline-random* | 19.7 | 21.6 | 19.7 | 56.7 | 40.0 | 1.15 | 0.0 | 6.7 |

Rules are in italics. An empty tile answered "none" counts as fully correct in S2, so "always none" scores 50%.

- **Fire and no-fire tiles are balanced 30/30**, so no answer wins by default. An earlier build had fire on 73%
  of tiles, which flattered "yes"-heavy models; we rebalanced it.
- **Saying whether there is a fire is only modestly above chance:** 65.0% for Qwen3-VL-8B and 56.7% for
  Gemma-4-26B, against 50%.
- **At locating fires, neither model beats answering "none" every time** (F1 at ±6: 44.3% Gemma, 33.0% Qwen,
  50.0% for the rule). Their false alarms and misses cost more than their correct marks earn.
- **They fail in opposite ways.** Qwen3-VL-8B is trigger-happy: it reports a fire on half of the fire-free tiles
  and overcounts by about one. Gemma-4-26B is cautious: 10% false alarms, but it misses many fires.
- **Smoldering spots are the hard case:** F1 46% (active) vs 24% (smoldering) for Qwen, 39% vs 10% for Gemma.
  Partial occlusion hurts both (Qwen 36% → 22%, Gemma 52% → 11%).
- **False alarms are the decoys:** 77% (Qwen) and 100% (Gemma) of invented fires land on mist, autumn foliage or
  dark clearings.
- **Twin pairs** (a fire tile and its fire-free copy, both right): 29% for Qwen, 0% for Gemma.
- **Limitations:** only the two vision models still on our server were scored (the others were deleted after
  SightLine scoring). There are 20 scenes per altitude, so we make no altitude claims. Fires are synthetic
  composites on real photos.

## Docker

```bash
docker build -t sightline .
docker run --rm sightline              # the SAR tests
docker run --rm sightline pytest -q    # all 88 tests (CPU, OSMesa rendering)
```

The image could not be built on our GPU server, where our account has no Docker access. Instead we installed the
Dockerfile's exact packages into a fresh Python 3.11 environment and ran the full suite: 88 passed
(`docs/validation/pytest_dockerfile_env_py311.log`). Validation evidence (test logs, build logs, a sample of SAR
items) is in `docs/validation/`. A 2–3 minute walkthrough script is in `docs/demo_script.md`.
