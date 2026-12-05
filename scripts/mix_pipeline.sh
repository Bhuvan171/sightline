#!/usr/bin/env bash
# Fine-tune on Netherlands + other Himalayan valleys (never Chamoli), then score on both v2 test sets.
# Run after `python -m sightline.prepare --config configs/v2.yaml --region himalaya` has made the train patches.
set -u
cd "$(dirname "$0")/.."
export PYOPENGL_PLATFORM=egl
PY=.venv/bin/python
NAME=qwen3-vl-8b-ft-mix
OUT=runs/ft/qwen3vl8b-sightline-v2mix
log() { echo "[$(date -u +%H:%M:%S)] $*"; }

[ -f data/v2/him_train/build_log.json ] || \
  $PY -m sightline.build --config configs/v2.yaml --split him_train --out data/v2 --workers 10 > runs/logs/build_v2_him_train.log 2>&1
log "him_train built: $(grep -c . data/v2/him_train/items.jsonl) items"
$PY -m finetune.make_sft --items data/v2/him_train/items.jsonl --scenes data/v2/him_train/scenes.jsonl \
    --out data/v2/him_train/sft.jsonl --config configs/v2.yaml
$PY -m finetune.make_subset --data data/v2/train data/v2/him_train --scale ${NL_SCALE:-0.55} ${HIM_SCALE:-0.6} \
    --out data/v2/sft_mix.jsonl
tmux send-keys -t sightline:serve2 C-c          # free the GPU held by the v2 LoRA server
sleep 20
log "fine-tune (mix) starting"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv-train/bin/python finetune/train.py \
    --data data/v2/sft_mix.jsonl --images data/v2/train/images --out $OUT \
    --epochs 1 --batch 1 --accum 16 --qlora > runs/logs/ft_v2mix.log 2>&1
log "fine-tune (mix) exited ($?)"
rm -rf $OUT/checkpoint-*
tmux send-keys -t sightline:serve2 "cd $PWD && .venv-vllm/bin/vllm serve Qwen/Qwen3-VL-8B-Instruct --port 8001 \
--gpu-memory-utilization 0.30 --max-model-len 12288 --max-num-seqs 16 --limit-mm-per-prompt '{\"image\": 2}' \
--served-model-name $NAME-base --enable-lora --max-lora-rank 16 --lora-modules $NAME=$OUT/final \
2>&1 | tee runs/logs/serve2_ft_mix.log" Enter
until curl -s localhost:8001/v1/models | grep -q "\"$NAME\""; do sleep 10; done
E="$PY -m sightline.evaluate --model $NAME --run-name $NAME --base-url http://localhost:8001/v1 --concurrency 32 --max-tokens 1024"
$E --items data/v2/him_test/core.jsonl --out results/v2/him_test/$NAME.jsonl
$E --items data/v2/nl_test/core.jsonl --out results/v2/nl_test/$NAME.jsonl
$E --items data/v2/nl_test/briefs.jsonl --out results/v2/nl_test_briefs/$NAME.jsonl
tmux send-keys -t sightline:serve2 C-c
log "MIX_PIPELINE_DONE"
