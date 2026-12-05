#!/usr/bin/env bash
# Restart the model downloader (tmux window `fetch`) when a partial download stops growing for 5 minutes.
cd "$(dirname "$0")/.."
HUB=~/.cache/huggingface/hub
while pgrep -f "scripts/download_models.py" >/dev/null; do
  stale=$(find $HUB -name "*.incomplete" -mmin +5 2>/dev/null)
  if [ -n "$stale" ]; then
    echo "[$(date -u +%H:%M)] stalled: $stale -> restarting downloader"
    tmux send-keys -t sightline:fetch C-c; sleep 5; tmux send-keys -t sightline:fetch C-c; sleep 5
    find $HUB -name "*.incomplete" -mmin +5 -delete
    tmux send-keys -t sightline:fetch "clear; .venv/bin/python scripts/download_models.py --wait 2>&1 | tee -a runs/logs/download_v2.log" Enter
    sleep 120
  fi
  sleep 60
done
echo "[$(date -u +%H:%M)] downloader finished; watchdog exits"
