# TerrainSight: Project Brief

**Innodata AI Hackathon 2026 · Track 2: Visual Task Factory**
As of 3 December 2026 · Submission deadline: 6 December 2026, 11:59 PM IST
*(TerrainSight is a working name.)*

> **In one line:** TerrainSight tests whether AI vision models can tell what a drone can and can't see over real terrain during a disaster. Every answer is calculated exactly with geometry.
>
> **Priority:** **SightLine** (drone line-of-sight) is the core of the project. It is built first and built fully. Everything else is an add-on that starts only once SightLine works end to end.

---

## Contents

1. [The short version](#1-the-short-version)
2. [Why this matters](#2-why-this-matters)
3. [Priority order](#3-priority-order)
4. [SightLine: the core task](#4-sightline-the-core-task)
5. [Add-on task families](#5-add-on-task-families)
6. [How the pipeline works](#6-how-the-pipeline-works)
7. [Where AI, ML and LLMs come in](#7-where-ai-ml-and-llms-come-in)
8. [What exactly we are benchmarking](#8-what-exactly-we-are-benchmarking)
9. [Finalised vs still open](#9-finalised-vs-still-open)
10. [Glossary](#10-glossary)
11. [Sources](#11-sources)

---

## 1. The short version

TerrainSight is a factory that makes test questions about drone views of real terrain during disasters, and grades AI vision models on them.

- **Real ground:** every picture is drawn by our code from real height maps.
- **Exact answers:** every answer is calculated with geometry. Nothing is guessed by a person or an AI.
- **Main question type (SightLine):** *"Can the drone see the rescue team from where it is hovering?"*
- **AI on top:** LLMs write realistic incident briefs, an automated search hunts for cases models get wrong, and we fine-tune a small open model on our data.

---

## 2. Why this matters

AI vision models are being proposed as the "eyes" of drones and emergency teams. Nobody has tested whether they understand terrain geometry.

- **What exists:** disaster AI research is almost all about recognising things in photos, such as damaged buildings, flood water, smoke or landslides.
- **The closest benchmark:** Geo3DVQA asks 3D questions about aerial photos. Its only visibility task is a blended score. Even so, the best commercial models scored only about 31–34%.
- **The gap:** no benchmark asks exact, checkable questions like *"can point A see point B?"* We searched arXiv, Semantic Scholar and about 70 public hackathon entries and found none.
- **Why it is hard for AI:** answering means building a 3D picture in your head and imagining it from somewhere other than the camera. A 2026 study (FlipSet) found that models mostly just report what the camera sees.

---

## 3. Priority order

| # | What we build | Why it sits here |
|---|---|---|
| **1** | **SightLine, end to end:** data → scene → answer → picture → question → twin | **The core idea, and the thing nobody has tested** |
| 2 | LLM scenario writer with read-back check | Cheap to build; gives the LLM component |
| 3 | Fine-tune Qwen3-VL-8B on SightLine data | Shows our data teaches a model; Innodata sells training data |
| 4 | WaterPath | Reuses the same height maps and renderer |
| 5 | RisingWater | Same engine, plus the dike and polder twist |
| 6 | Hard-case hunter, tool agent, error explainer, CutOff | Only if time is left |

> **Rule:** nothing in rows 4–6 starts until SightLine works end to end.

---

## 4. SightLine: the core task

**The idea.** The picture shows the scene from one place: the camera. The question asks about visibility from somewhere else: the drone. To answer, a model has to build a 3D picture in its head and look from the drone's position.

**Real-world use.**
- Placing drone radio relays for rescue teams
- Siting fire-watch cameras
- Pilots keeping their drone in view, which most drone rules require

**Example questions.**
- Which of targets A–D can the drone at 120 m see?
- Where should the relay drone hover (P1–P4) so both the rescue team and the base can see it?
- Can the pilot at P keep the drone in view?
- *Hard tier:* is the radio link to the team clear enough? (See the Fresnel zone, below.)

**How the answer is computed.** Trace a straight line from the drone to each target over the height map, which already includes buildings. Each target is either blocked or clear. A second, independent ray-caster must agree.

**The trap we test.** Models answering *"what the camera sees"* instead of *"what the drone sees"*. Every target is labelled twice (visible from the drone? visible in the picture?), so we can catch this exactly.

**Difficulty settings.**
- Angle between camera and drone (0°–180°)
- Drone height and distance to the targets
- Number of blocking hills or buildings
- How close the line passes to an obstacle
- Top-down map vs oblique drone view

**Twins.** One small edit flips the answer: raise the drone 20 m, move a target behind a building, or add a building.

**Hard tier: radio links.** A radio signal needs more than a clear line. It needs a cigar-shaped space around the line (the Fresnel zone) to stay mostly clear. At 2.4 GHz over 2 km, that zone has a radius of about 8 m at mid-path.

---

## 5. Add-on task families

*Built only after SightLine works. They share the same height maps and renderer.*

| Family | Real-world use | Example question | How the answer is computed | The trap we test |
|---|---|---|---|---|
| **WaterPath** | Flash floods, cloudbursts, debris flows, chemical spills | If a cloudburst hits point A, which villages does the water reach? | Standard water-flow routing (D8, via the pysheds library): each cell drains to its steepest neighbour | Assuming water flows "down the picture", or mistaking ridges for valleys |
| **RisingWater** | River floods, storm surges, dike breaches | If the river rises 2 m, which houses flood, and which stay dry but get cut off? | Flood-fill outward from the river; only connected low ground floods | "Everything low floods": low polders behind a dike stay dry until the dike breaks |
| CutOff *(stretch)* | Road access after earthquakes or landslides | Debris blocks some roads. Can an ambulance reach the hospital from A? | Path search on the OpenStreetMap road network | Missing a blocked link, or a detour around it |

---

## 6. How the pipeline works

The answer is fixed before any AI model sees the picture.

1. **Load real ground.** Cut a patch from an open height map.
   - Main region: the Netherlands (AHN4, 0.5 m detail, includes buildings).
   - Held-out region: a Himalayan valley (Copernicus, 30 m detail).
2. **Set up the scene.** A random seed places the drone, targets and other markers. The scene is saved as a small JSON file.
3. **Compute the answer.** Exact solvers work it out from the height map.
4. **Draw the picture.** Render a drone-style oblique view or a top-down map, with clear labelled markers.
5. **Write the question.** A template, or an LLM-written incident brief, turns the scene into a question with fixed answer choices.
6. **Check.** Answer, picture and question must agree; anything that doesn't is dropped.
7. **Make a twin.** One small edit flips the answer.

---

## 7. Where AI, ML and LLMs come in

> **Rule:** AI writes, searches or explains. The geometry solvers always decide the right answer.

| Part | What it does | Type of AI | How we keep it honest | Priority |
|---|---|---|---|---|
| **Scenario writer** | Writes realistic incident briefs (e.g. *"Cloudburst over the upper valley at 02:10, team pinned near the bridge"*) from the scene file | LLM | A second LLM reads the brief back into a scene file; if the two files differ, the item is dropped | **Must** |
| **Fine-tuning** | Trains a small open vision model on SightLine data, tested on the held-out Himalayan region | Deep learning (Qwen3-VL-8B, 4-bit QLoRA on the hydra A100) | Train and test regions never overlap, so gains can't come from memorisation | **Must** |
| Hard-case hunter | Tries generator settings (drone height, viewpoint angle) to find where models break | ML search (Optuna) or an LLM agent | The solvers label everything it proposes | Should |
| Tool-using agent | An LLM that can call a depth estimator, a segmenter and our line-tracing tool, compared with a plain model | LLM agent + deep learning tools | The same exact answers grade both | If time |
| Error explainer | Sorts model explanations into failure types (camera view, misread terrain, ignored height) | LLM | We hand-label about 50 and report how often the LLM agrees with us | If time |

Fine-tuning matters for the pitch: Innodata sells training data, so showing our data improves a model speaks directly to their business.

---

## 8. What exactly we are benchmarking

We measure whether AI vision models can reason about terrain geometry in disasters, and exactly where and why they fail. Every model gets the same items. Results are reported per family and per difficulty level.

### SightLine (core)

| Question we ask about the models | How we measure it | What failure looks like |
|---|---|---|
| Can they judge visibility from a viewpoint that isn't the camera? | Accuracy as the angle between camera and drone grows from 0° to 180° | Accuracy falls as the angle grows |
| Do they answer from the camera's view instead of the drone's? | **Egocentric error rate:** on items where the camera and the drone see different things, how often the wrong answer matches the camera | A high rate means they never really took the drone's viewpoint |
| Do they notice a small change that flips the answer? | **Twin accuracy:** both items of a twin pair correct | They give the same answer to both twins |
| Are their answers consistent with each other? | Count of physics violations, e.g. *"sees it at 80 m, not at 120 m"* | Any violation is provably wrong |
| Is the problem seeing, or reasoning? | Same question with the scene given as text (a height-profile table) vs as an image | Much better on text means perception is the bottleneck |
| Does wording change the result? | Template questions vs LLM-written incident briefs | A big gap means realistic language throws them |
| Does our data teach a model? | Fine-tuned Qwen3-VL-8B before and after, tested on the unseen Himalayan region | No gain, or gains only on the training region |

### Add-on families

| Question we ask about the models | How we measure it | What failure looks like |
|---|---|---|
| Can they read which way the ground slopes? (WaterPath) | Accuracy, and how often wrong answers follow "down the picture" | Water sent uphill, or ridges read as valleys |
| Do they understand that only connected low ground floods? (RisingWater) | Accuracy on dike and polder items vs plain river items | Dry polders marked as flooded |

*If time allows, we also compare a plain model with a tool-using agent on the same items.*

---

## 9. Finalised vs still open

The idea, SightLine as the priority, the data sources and the answer solvers are locked. Model choice and logistics are not.

| Decision | Choice | Status |
|---|---|---|
| Concept and track | TerrainSight: drone-view terrain geometry for disaster response, Track 2 (Visual Task Factory) | **Finalised** |
| Task families | **SightLine first (priority)**; then WaterPath, RisingWater; CutOff only if time allows | **Finalised** |
| Main data source | AHN4 Netherlands height maps, 0.5 m, CC-0 open licence (South Limburg hills plus one polder-and-dike area) | **Finalised** |
| Held-out data source | Copernicus GLO-30 height map (30 m, free licence) of one Himalayan valley, e.g. in Uttarakhand | **Finalised** |
| Answer solvers | Line tracing plus a mesh ray-caster as second check (SightLine); pysheds water routing; flood-fill | **Finalised** |
| AI parts | Scenario writer and fine-tuning (must); hard-case hunter (should); tool agent and error explainer (if time) | **Finalised** |
| Fine-tune base model | Qwen3-VL-8B, 4-bit QLoRA, on the hydra A100 (fits in the 20–30 GB usually free) | Proposed |
| Renderer | NumPy for top-down maps; pyvista or pyrender for oblique drone views (Blender only if time) | Proposed |
| Exact map tiles and valley | Pick tiles with real relief, buildings, a river and a dike | Open |
| LLM for briefs and read-back | Two different model families, e.g. Claude Haiku 5.5 and Gemini 3.8 Flash | Open |
| Team split | Solo: SightLine plus fine-tuning, then WaterPath. 3–4 people: all three families plus the tool agent | Open |
| Hydra GPU time | About 6–10 hours for the fine-tuning run | Open |
| Models we benchmark | Open-source first, run on hydra (e.g. Qwen3.8 27B, InternVL3.5); paid APIs (Gemini, GPT, Claude) as fallback | Later |
| API budget | Roughly tens of dollars if APIs are needed | Later |

---

## 10. Glossary

| Term | Plain meaning |
|---|---|
| Height map (DEM) | A grid where every cell stores how high the ground is at that spot |
| AHN4 | The Netherlands' open height map, 0.5 m per cell, measured by laser from aircraft |
| Copernicus GLO-30 | A free worldwide height map from the EU, 30 m per cell |
| Line of sight | Whether a straight line between two points is blocked by ground or buildings |
| Fresnel zone | The cigar-shaped space around a radio link that must stay mostly clear for a strong signal |
| Egocentric error | Answering from the camera's point of view when the question asks about someone else's |
| Twin item | A copy of a test item with one small edit that flips the correct answer |
| D8 routing | The standard rule for water flow on a grid: each cell drains to whichever of its 8 neighbours is steepest downhill |
| Flood-fill | Spreading water outward from the river only through connected cells below the water level |
| Polder | Low land protected by dikes; it stays dry unless a dike breaks |
| VLM | Vision-language model: an AI that takes an image plus text and answers in text |
| QLoRA | A cheap way to fine-tune a large model by training small add-on weights on a compressed (4-bit) copy |
| Held-out region | A place the fine-tuned model never saw in training, used to test whether it really learned |

---

## 11. Sources

- [Innodata AI Hackathon on Hack2skill](https://hack2skill.com/event/innodata/): tracks, judging weights, deadline
- [Geo3DVQA (arXiv 2512.07276)](https://arxiv.org/html/2512.07276v2): closest existing benchmark and its scores
- [FlipSet: Egocentric Bias in Vision-Language Models (arXiv 2602.15892)](https://arxiv.org/html/2602.15892): models answer from the camera's view
- [VB: Visibility Benchmark (arXiv 2603.06680)](https://arxiv.org/html/2603.06680) and [SpaceCast-Bench (arXiv 2610.12402)](https://arxiv.org/pdf/2610.12402): visibility tests on photos and indoor scans only
- [AHN4 height map (Google Earth Engine catalogue)](https://developers.google.com/earth-engine/datasets/catalog/AHN_AHN4) and [AHN DTM on data.overheid.nl](https://data.overheid.nl/en/dataset/47567-actueel-hoogtebestand-nederland--ahn--dtm): 0.5 m, CC-0
- [Copernicus DEM on the AWS open data registry](https://registry.opendata.aws/copernicus-dem/): GLO-30 free licence
- [pysheds](https://github.com/pysheds/pysheds): water-flow routing (D8) and flood mapping
- [Qwen3-VL](https://github.com/qwenlm/qwen3-vl): fine-tune base model family
- [Roboflow Vision Evals](https://playground.roboflow.com/evals): current open-weight leader (Qwen3.8 27B), November 2026
