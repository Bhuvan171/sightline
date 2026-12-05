#!/usr/bin/env bash
# Keep running the panel on the core sets until downloads have finished and a full pass finds nothing to do.
# Dataset version: SIGHTLINE_VERSION (default v2).
cd "$(dirname "$0")/.."
V=${SIGHTLINE_VERSION:-v2}
while true; do
  before=$(cat results/$V/*/*.jsonl 2>/dev/null | wc -l)
  # 0.60: the 32B/30B FP8 models need ~35 GB of weights plus KV cache on one 80 GB A100
  .venv/bin/python scripts/run_panel.py --core --max-frac 0.60 --data data/$V --results results/$V "$@"
  after=$(cat results/$V/*/*.jsonl 2>/dev/null | wc -l)
  if ! pgrep -f "scripts/download_models.py" >/dev/null && ! pgrep -f "finetune/train.py" >/dev/null \
     && [ ! -f runs/logs/.ft_pending ] \
     && [ "$before" = "$after" ]; then echo PANEL_DONE; break; fi
  sleep 60
done
