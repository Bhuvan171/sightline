# SightLine: 2–3 Minute Walkthrough Video Script

Open the interactive report locally before recording:
```bash
python3 -m http.server 7860 --directory site
# Visit http://localhost:7860/
```

---

## 0:00–0:30 · The Problem & Why Errors Matter

**Show:** `site/index.html` header and one active-fire tile (`site/sar_img/sar_0001.jpg`).

> Fire-watch drones are increasingly paired with vision-language models to spot early forest ignitions before a fire crowns out of control. Two errors matter in practice: missing a small smoldering ignition lets a wildfire spread, while mistaking morning mist or orange autumn trees for fire wastes firefighting sorties. We built **SightLine**, an automated task factory that tests whether VLMs can actually detect and localize early woodland fires over real aerial imagery.

---

## 0:30–1:20 · Automated Task Factory & Anti-Shortcut Design

```bash
make build
```

**Show:** `data/sar/images/sar_0001.jpg` alongside `data/sar/images_verify/sar_0001_gt.jpg` and `sar_0003_gt.jpg`.

> Nothing is hand-labelled. We pull real 8 cm-per-pixel Dutch woodland orthophotos across six forest sites and composite physically grounded early fires—a jagged charred scar, active flame tongues or dull smoldering embers, optional partial canopy occlusion, and a billowing smoke plume drifting downwind—next to realistic false-positive traps: morning mist wisps, autumn foliage patches, and dark clearings.
>
> Every image carries a crisp 0-to-100 coordinate grid and generates three questions: presence (S1), ignition-core coordinates (S2), and count (S3). Coordinates are graded by one-to-one Hungarian matching within ±6 and ±10 grid units, and every fire tile has an empty decoy-only twin so "always yes" cannot score.

```bash
make test
```

> Seventeen unit and mutation tests verify coordinate round-trips, answer parsing, Hungarian tolerance matching, and full end-to-end builds. And a classical Difference-of-Gaussians blob detector scores only 18.4% F1, confirming models cannot cheat by spotting compositing seams.

---

## 1:20–2:15 · Live Results & Interactive Map Inspector

**Show:** `site/index.html` — leaderboard table, knob breakdowns, and the Map Inspector toggling Ground Truth, Distractors, and Model Predictions on `sar_0001`, `sar_0002`, and `sar_0003`.

> Across 60 scenes and 180 questions, both Qwen3-VL-8B (54.2% F1@±6) and Gemma-4-26B-A4B (42.2%) beat every baseline rule, but they fail in completely opposite ways.
>
> Qwen3-VL-8B is trigger-happy: it catches most fires (80% presence accuracy) but raises false alarms on half of the fire-free tiles. Gemma-4-26B is cautious (just 6.2% false alarms), yet misses over half of the fires.
>
> Looking at our difficulty breakdowns, both models collapse on smoldering spots (Qwen drops from 75% to 46%; Gemma from 56% to 17%) and partial canopy occlusion (60% to 36% for Qwen; 51% to 17% for Gemma). And when models invent a fire, 81% to 100% of those false alarms land directly on our mist, autumn foliage, or dark clearing decoys.

---

## 2:15–2:40 · Reproducibility & Close

**Show:** `Dockerfile` and `make report`.

> The entire pipeline—tile fetching, fire synthesis, baseline checks, vLLM and OpenRouter evaluation, and this interactive inspector—runs from one repo and packages cleanly in Docker. Thank you.
