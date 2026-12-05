#!/usr/bin/env bash
# Start a vLLM OpenAI-compatible server in tmux window "serve" of session "sightline".
# usage: scripts/serve.sh <hf_model_id> [port] [gpu_mem_fraction] [extra vllm args...]
# gpu_mem_fraction is a fraction of the WHOLE 80 GB card; keep it below what nvidia-smi shows free.
set -euo pipefail
MODEL=$1; PORT=${2:-8000}; FRAC=${3:-0.36}; shift $(( $# < 3 ? $# : 3 ))
cd "$(dirname "$0")/.."
tmux kill-window -t sightline:serve 2>/dev/null || true
tmux new-window -t sightline -n serve
tmux send-keys -t sightline:serve "cd $PWD && .venv-vllm/bin/vllm serve $MODEL --port $PORT --gpu-memory-utilization $FRAC --max-model-len 12288 --max-num-seqs 16 --limit-mm-per-prompt '{\"image\": 2}' $* 2>&1 | tee runs/logs/serve_$(basename $MODEL).log" Enter
echo "waiting for http://localhost:$PORT ..."
for i in $(seq 1 180); do
  if curl -s "http://localhost:$PORT/v1/models" >/dev/null 2>&1; then echo "server up"; exit 0; fi
  sleep 10
done
echo "server did not come up; see runs/logs/serve_$(basename $MODEL).log"; exit 1
