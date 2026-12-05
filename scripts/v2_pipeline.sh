#!/usr/bin/env bash
# v2 end to end once the builds are running: core sets + baselines -> panel (tmux window `panel`) ->
# SFT data from the v2 train split -> LoRA fine-tune v2 -> score the fine-tuned model.
set -u
cd "$(dirname "$0")/.."
export PYOPENGL_PLATFORM=egl
PY=.venv/bin/python
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
wait_file() { until [ -f "$1" ]; do sleep 30; done; }

touch runs/logs/.ft_pending            # keeps panel_loop.sh alive until the v2 fine-tune has been scored
for split in nl_test him_test; do
  wait_file data/v2/$split/build_log.json
  log "$split built"
  $PY scripts/make_core.py --split $split --data data/v2
  $PY -m sightline.baselines --items data/v2/$split/items.jsonl --out-dir results/v2/$split
done
log "core sets + baselines ready; starting the v2 panel"
tmux send-keys -t sightline:panel "cd $PWD && SIGHTLINE_VERSION=v2 scripts/panel_loop.sh 2>&1 | tee -a runs/logs/panel_v2.log" Enter

wait_file data/v2/train/build_log.json
log "train built"
while pgrep -f "finetune/train.py --data data/v1" >/dev/null; do sleep 60; done
rm -rf data/v1/train/images          # v1 fine-tune finished; v1 is regenerable from configs/v1.yaml
$PY -m finetune.make_sft --items data/v2/train/items.jsonl --scenes data/v2/train/scenes.jsonl \
    --out data/v2/train/sft.jsonl --config configs/v2.yaml
$PY -m finetune.make_subset --data data/v2/train --out data/v2/train/sft_12k.jsonl
log "fine-tune v2 starting"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv-train/bin/python finetune/train.py \
    --data data/v2/train/sft_12k.jsonl --images data/v2/train/images --out runs/ft/qwen3vl8b-sightline-v2 \
    --epochs 1 --batch 1 --accum 16 --qlora > runs/logs/ft_v2.log 2>&1
log "fine-tune v2 exited ($?)"
rm -f runs/logs/.ft_pending           # panel_loop.sh scores qwen3-vl-8b-ft on its next pass, then finishes
log "V2_PIPELINE_DONE"
