# GPU Coding-Agent Handoff Prompt (Fire-SAR Pivot)

Copy and paste the prompt below to your teammate's AI coding agent on the GPU server (it should also read `PROJECT_CONTEXT.md` and `README.md`):

---

We are submitting `https://github.com/Bhuvan171/sightline` to **Innodata AI Hackathon 2026 — Track 2 (Visual Problem & Model Evaluation)** with **~1 hour left**.
Read `PROJECT_CONTEXT.md` and `README.md` first for full context.

I just pulled your commit `a193cdc`, pivoted our SAR module to **SightLine Fire-SAR (`sar-fire-v1` — realistic early-stage forest fire detection & ignition-core localization)** because the muted-people pilot was too ambiguous (0/44 and 1/44 detections), verified 60 live forested PDOK scenes (`0 drops`, `17 passed` in `tests/test_sar.py`, `baseline-blob` S2 F1@6 = `18.4%`), and pushed to `main`.

Please execute the following in priority order on this GPU machine, verifying each step:

### 1. Pull Latest & Build the 60 Forest-Fire Scenes (~1 min)
```bash
git pull
rm -rf data/sar
.venv/bin/python -m sightline.sar_build --config configs/sar.yaml --out data/sar --n-scenes 60 --seed 42
```
Verify `data/sar/build_log.json` shows 60 balanced scenes (180 items across S1/S2/S3, `active`/`smoldering`/`none`, `60m`/`100m`/`160m`) and 0 drops.

### 2. Score Cached vLLM Models on Fire-SAR (~10–15 min)
Run the cached models on the server right now (starting with `--skip-think` or `--only` for speed):
```bash
# Score cached instruct models on data/sar/items.jsonl (automatically refreshes baselines + site/sar.html)
.venv/bin/python scripts/sar_panel.py --skip-think

# Or explicitly target the models currently cached on the server:
# .venv/bin/python scripts/sar_panel.py --only qwen3-vl-8b,gemma-4-26b-a4b,qwen3-vl-8b-ft
```
Print the final markdown table + knob breakdowns:
```bash
.venv/bin/python scripts/sar_table.py
```

### 3. Refresh Validation Evidence, README & Demo Script (~10 min)
1. **Run full test suite & save log:**
   - Run `PYOPENGL_PLATFORM=egl .venv/bin/python -m pytest -q | tee docs/validation/pytest.log` (should be **88 passed**: 71 SightLine + 17 Fire-SAR).
   - Copy `data/sar/build_log.json` → `docs/validation/sar_build_log.json` and `head -n 15 data/sar/items.jsonl > docs/validation/sar_items_sample.jsonl`.
2. **Update `README.md`:**
   - Update the SAR section to describe **SightLine Fire-SAR (`sar-fire-v1`)**, add the new Fire-SAR leaderboard from `scripts/sar_table.py`, document the honest engineering progression (why we ran the people pilot first, observed 0/44 & 1/44 detections, and pivoted to physically grounded forest fires with `active`/`smoldering` stages and `mist`/`autumn_patch`/`dark_clearing` distractors), and note the `88 tests` count.
3. **Update `docs/demo_script.md`:**
   - Update the SAR portion of the 2–3 minute demo script to walk through `site/sar.html`, `site/sar_img/sar_0001_gt.jpg` (`active` 60m), `sar_0003_gt.jpg` (`smoldering` 100m occluded), and the new Fire-SAR findings.

### 4. Final Verification & Push
- Re-run `make sar-report` and `make test`.
- Commit and push `results/sar/`, `site/sar.html`, `site/sar_img/`, `docs/validation/`, `docs/demo_script.md`, and `README.md` to `main`.
