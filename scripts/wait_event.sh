#!/usr/bin/env bash
# Exit (printing the event) on the next panel result/skip/failure, fine-tune end/crash, or download stop.
cd "$(dirname "$0")/.."
p0=$(wc -l < runs/logs/panel_v2.log)
while true; do
  new=$(tail -n +$((p0 + 1)) runs/logs/panel_v2.log | grep -E "acc=|skip |did not come up|not available|PANEL_DONE|Traceback" | grep -v "not available yet")
  if [ -n "$new" ]; then echo "PANEL: $new"; exit 0; fi
  if grep -q "train_runtime\|Traceback\|out of memory" runs/logs/ft_v2.log 2>/dev/null && [ ! -f runs/logs/.ft_reported ]; then
    touch runs/logs/.ft_reported; echo "FINETUNE: $(tr '\r' '\n' < runs/logs/ft_v2.log | grep -E 'train_runtime|Error|Traceback' | tail -2)"; exit 0; fi
  if [ -f runs/logs/DOWNLOAD_STOPPED.txt ] && [ ! -f runs/logs/.dl_reported ]; then
    touch runs/logs/.dl_reported; echo "DOWNLOAD: $(cat runs/logs/DOWNLOAD_STOPPED.txt)"; exit 0; fi
  sleep 30
done
