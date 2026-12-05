#!/usr/bin/env bash
# Resumable download of one large HF file with curl (reconnects whenever the speed drops), then sha256 check
# and placement into the HF cache. Usage: resume_download.sh <repo> <file> <sha256> <part-path>
set -u
REPO=$1; FILE=$2; SHA=$3; PART=$4
URL="https://huggingface.co/$REPO/resolve/main/$FILE"
until curl -sSL -C - --speed-limit 1000000 --speed-time 60 -o "$PART" "$URL"; do
  echo "[$(date -u +%H:%M)] reconnecting at $(du -h "$PART" | cut -f1)"; sleep 5
done
echo "[$(date -u +%H:%M)] downloaded $(du -h "$PART" | cut -f1); checking sha256"
[ "$(sha256sum "$PART" | cut -d' ' -f1)" = "$SHA" ] || { echo "SHA MISMATCH"; exit 1; }
D=$HOME/.cache/huggingface/hub/models--${REPO/\//--}
mv "$PART" "$D/blobs/$SHA"
for s in "$D"/snapshots/*/; do ln -sfn "../../blobs/$SHA" "$s$FILE"; done
echo "[$(date -u +%H:%M)] RESUME_OK $FILE"
