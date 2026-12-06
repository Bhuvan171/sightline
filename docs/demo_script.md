# SightLine: 2–3 minute walkthrough video

Record from the repo root on the GPU box. Open the sites through a local server:
`python3 -m http.server 7860 --directory site`, then `http://localhost:7860/` and `http://localhost:7860/sar.html`.

---

## 0:00–0:20 · The problem

**Show:** `site/index.html`, the hero and demo.

> Drones are getting AI eyes. We test whether those eyes know what a drone can actually see over real terrain.
> The picture comes from a camera; the question is about the drone. Every answer is proven by geometry.

## 0:20–0:55 · The task factory and how answers are verified

```bash
PYOPENGL_PLATFORM=egl .venv/bin/python scripts/verify_item.py
```

> This re-checks one question live. Solver A walks every grid crossing along the sight line. That is exact,
> because the terrain is linear between crossings. Here the line passes 19 m underground through the hill.
> Solver B ray-casts through 18 million triangles with Open3D. Solver C renders the drone's own view on the GPU.
> All three say "no". The drone would need 158 m; it is at 45 m. At 5 m below and above that height, all three
> flip together. The deciding gap is 9 px in the photo, so the picture shows the answer.

```bash
make test        # 88 tests: 71 SightLine + 17 SAR
```

> The solvers are pinned to known answers: flat ground is visible, a wall blocks, A sees B exactly when B sees A,
> and a higher drone never sees less.

## 0:55–1:35 · What we found (SightLine)

**Show:** the leaderboard, then "Are models just using the drone's height?" on `site/index.html`.

> 16 open-weight vision-language models from 8 families, all run locally. No model clearly beats the rule "a
> higher drone sees more", which never looks at the picture: 59.8%.
> Most models just say yes. When the line is blocked, the median model says yes 82% of the time.
> Given the exact heights as text, top models get about 99%; from the photo, about 60%. They can reason; they
> can't see.
> Only Qwen3-VL-32B holds up where the height rule is wrong (61%). Our fine-tune gains 15 points, but mostly
> by learning the height cue. Nothing beats chance in the Himalaya.

## 1:35–2:20 · SightLine SAR: spotting early forest fires from the air

```bash
make sar-build
```

**Show:** one tile in `data/sar/images/` next to its answer overlay in `data/sar/images_verify/`.

> Real 8 cm aerial photos of Dutch woodland. We composite small early fires, active flames or smoldering
> burn spots with drifting smoke, next to look-alikes: mist, orange autumn trees and dark clearings. Shot from
> 60, 100 or 160 m. Questions: is there a fire, where does it start on a 0–100 grid, and how many. Points are
> graded by one-to-one Hungarian matching within ±6 and ±10 units, and every fire tile has an empty twin, so
> "always yes" can't score.

**Show:** `site/sar.html`, the leaderboard and the map inspector.

> Fire and no-fire tiles are balanced 30/30. Saying whether there is a fire is only modestly above chance
> (65% Qwen, 57% Gemma), and at locating fires neither beats answering "none". Qwen raises false alarms on half
> the empty tiles; Gemma misses most smoldering fires. Invented fires land on mist and autumn trees.

## 2:20–2:40 · Close

> One factory, two visual problems, answers verified by construction, and a diagnostic that shows where models
> fail: perception, not reasoning. Everything is open: `github.com/Bhuvan171/sightline`.
