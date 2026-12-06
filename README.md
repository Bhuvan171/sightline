# SightLine: can AI spot early forest fires from the air?

**Innodata AI Hackathon 2026 · Track 2 (Visual Problem & Model Evaluation)**

SightLine is a task factory and benchmark for early forest-fire detection from drone imagery. It composites small
fires (active flames or smoldering burn spots with smoke) and look-alike decoys onto real 8 cm/px aerial photos of
Dutch woodland. Every fire's position is known exactly, because the generator placed it. Open-weight vision-language
models must say whether there is a fire, where it starts, and how many there are.

Interactive leaderboard and map inspector: `site/index.html` (`make report`).

## Results

60 scenes (30 with fire, 30 without) and 3 questions per scene, so **180 questions per model**. All models run
locally with vLLM.

**Can the model find the fires?** On the 30 tiles that really have fire (49 fires in total):

| Model | Fire tiles flagged | Fires located (±6) | Fires located (±10) | Active fires (±10) | Smoldering fires (±10) |
|---|---|---|---|---|---|
| **Qwen3-VL-8B-Instruct** | **80.0%** | **53.1%** | **63.3%** | **73.1%** | **52.2%** |
| Gemma-4-26B-A4B (4-bit) | 23.3% | 38.8% | 38.8% | 65.4% | 8.7% |
| Kimi-VL-A3B-Instruct | 46.7% | 0.0% | 8.2% | 7.7% | 8.7% |
| *Rule: random guess* | 53.3% | 4.1% | 8.2% | 0.0% | 17.4% |
| *Rule: blob detector* | 33.3% | 0.0% | 2.0% | 0.0% | 4.3% |
| *Rule: always "no fire"* | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

"Located" means the model's point lands within 6 (or 10) units of the fire's origin on the 0–100 grid; each true
fire can be matched once. False alarms are not counted in this table; they are in the full leaderboard below.

**Qwen3-VL-8B flags 80% of fire tiles and locates 63.3% of fires, well ahead of Gemma-4-26B (23.3% and 38.8%),
Kimi-VL-A3B (46.7% and 8.2%) and every rule.**

### Why Qwen3-VL-8B does so much better

- **It sees the image in more detail.** Qwen received about 1,180 tokens per question, almost all of them image,
  against about 420 for Gemma. The fires are only 10–32 pixels wide in a 1024-pixel image; with roughly a third of
  the visual detail, Gemma loses most smoldering spots (8.7% found).
- **It is willing to call a fire.** Qwen said "fire" on 39 of 60 tiles, Gemma on 10 and Kimi on 16. That finds more
  real fires, at a price: Qwen also raises a false alarm on half of the fire-free tiles.
- **It reads the coordinate grid.** Qwen-VL models are trained to point at objects with coordinates. In the example
  below it answers (62, 78) for a fire at (62.4, 77.8). Kimi instead copied the example coordinates from the
  prompt, `(34, 72), (81, 19)`, on 19 of its 60 location answers, so it rarely lands on a real fire.

### What the rules are

The rules are simple baselines that never actually look for fire. A model has to beat them to show real skill.

- **Random guess:** answers yes or no at random and drops points at random places on the grid.
- **Blob detector:** classic image processing that marks the most unusual-looking spots. It mostly finds shadows
  and clearings, not fires.
- **Always "no fire":** answers "no fire" every time. It finds nothing, but because half the tiles really have no
  fire it scores 50% on the full leaderboard. That is why false alarms matter there.

### Full leaderboard (false alarms counted)

| Model | Location score (±6) | Location score (±10) | Presence accuracy | False alarms on fire-free tiles | Count error | Fire / no-fire twin pairs both right |
|---|---|---|---|---|---|---|
| *Rule: always "no fire"* | 50.0% | 50.0% | 50.0% | 0.0% | 0.82 | 0.0% |
| Gemma-4-26B-A4B (4-bit) | 44.3% | 44.3% | 56.7% | 10.0% | 0.93 | 0.0% |
| Kimi-VL-A3B-Instruct | 38.3% | 41.6% | **70.0%** | **6.7%** | **0.73** | 0.0% |
| Qwen3-VL-8B-Instruct | 33.0% | 37.9% | 65.0% | 50.0% | 1.17 | **28.6%** |
| *Rule: blob detector* | 31.7% | 32.5% | 48.3% | 36.7% | 0.85 | 0.0% |
| *Rule: random guess* | 19.7% | 21.6% | 56.7% | 40.0% | 1.15 | 0.0% |

The location score is an F1 over all 60 tiles: a correct "none" on a fire-free tile counts as fully right. Count
error is the average difference between the true and the answered number of fires. A twin pair is the same tile
with and without one fire.

- Once false alarms count, no model beats answering "no fire" on location. Qwen pays for its false alarms; Gemma
  and Kimi pay for missed fires.
- Kimi knows best *whether* there is a fire (70.0%, with the fewest false alarms and the best count), but not
  *where*.
- Smoldering fires and partial canopy cover are the hardest cases for every model, and invented fires land on
  the decoys: 77% of Qwen's and 100% of Gemma's false marks fall on mist, autumn foliage or dark clearings.

## Examples

### Found by Qwen only: one active fire, 60 m

<table>
<tr><th>What the model sees</th><th>Ground truth</th></tr>
<tr><td><img src="site/sar_img/sar_0001.jpg" width="420"></td><td><img src="site/sar_img/sar_0001_gt.jpg" width="420"></td></tr>
</table>

True fire at **(62.4, 77.8)**.

| Model | Fire? | Where | How many |
|---|---|---|---|
| Qwen3-VL-8B | yes | (62, 78), correct | 1, correct |
| Gemma-4-26B | no | none, missed | 0 |
| Kimi-VL-A3B | no | (34, 72), (81, 19): the prompt's example | 0 |

### Missed by everyone: smoldering fire under canopy, 100 m

<table>
<tr><th>What the model sees</th><th>Ground truth</th></tr>
<tr><td><img src="site/sar_img/sar_0003.jpg" width="420"></td><td><img src="site/sar_img/sar_0003_gt.jpg" width="420"></td></tr>
</table>

True fire at **(84.4, 86.6)**. All three models answered "no fire". Gemma's two marks, (10, 50) and (64, 74), land
on the two orange autumn-foliage decoys.

## How it works

- **Images:** real 8 cm/px PDOK aerial photos from 6 Dutch woodland sites, as a 1024×1024 tile with a 0–100 grid.
- **Fires:** active flames or smoldering burn spots with drifting smoke, generated in `sightline/sar_synth.py`.
  Decoys: mist wisps, orange autumn foliage and dark clearings.
- **Ground truth by construction:** the generator records every fire's origin. A legibility filter rejects fires
  that are too faint, too small or too close to an edge or to each other, and every scene gets a verification
  image like the ones above (`data/sar/images_verify/`).
- **Balanced:** 30 fire and 30 fire-free tiles, so no single answer wins by default. Seven fire tiles also
  have a fire-free twin of the same terrain.
- **Difficulty knobs:** drone altitude (60 m: 22–32 px fires; 100 m: 15–22 px; 160 m: 10–15 px), background
  clutter, fire stage, partial canopy cover, dusk haze, and number of fires (0–3).

| Task | Question | Graded by |
|---|---|---|
| S1 Presence | Are any forest fires visible? | yes / no |
| S2 Location | Give the (x, y) origin of each fire, or "none" | one-to-one matching within ±6 / ±10 grid units |
| S3 Counting | How many distinct fires? | exact count and average error |

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
make build    # 60 balanced scenes, 180 questions (downloads 18 PDOK woodland tiles)
make test     # 17 tests: parsing, Hungarian matching, generator checks
.venv/bin/python scripts/sar_panel.py    # score the open models in configs/models.yaml with local vLLM
make report   # baselines + site/index.html
.venv/bin/python scripts/sar_detection.py   # the fire-detection table above
```

## Docker

```bash
docker build -t sightline .
docker run --rm sightline
```

Validation logs and a sample of generated items are in `docs/validation/`; a walkthrough video script is in
`docs/demo_script.md`.

## Limitations and licence

- Fires and decoys are synthetic composites on real photos (RGB only, no thermal band).
- Three open-weight models on 60 scenes (20 per altitude), so trends by altitude are exploratory. No human
  baseline was collected.
- Aerial photos: PDOK `Actueel_orthoHR` (CC BY 4.0).
