"""Delete a model's weights from the HF cache once all its v2 results are complete (both test splits, plus the
incident-brief set for non-thinking models). Models in KEEP and the model vLLM is serving are never deleted.
Blobs are shared between models in this cache, so a blob is deleted only if no other model still links to it.

.venv/bin/python scripts/prune_models.py          # dry run: lists what would be deleted
.venv/bin/python scripts/prune_models.py --yes    # delete
"""
import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import yaml

HUB = Path.home() / ".cache/huggingface/hub"
KEEP = {"Qwen/Qwen3-VL-8B-Instruct",                     # base of our fine-tuned LoRA
        "cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit"}          # strongest model; kept for the hard-case hunter


def n_lines(p: Path) -> int:
    return sum(1 for _ in open(p)) if p.exists() else 0


def complete(m: dict, data: Path, res: Path) -> bool:
    core = "core_small.jsonl" if m.get("think") else "core.jsonl"
    for split in ("nl_test", "him_test"):
        if n_lines(res / split / f"{m['name']}.jsonl") < n_lines(data / split / core):
            return False
    briefs = data / "nl_test" / "briefs.jsonl"
    if not m.get("think") and (not briefs.exists()
                               or n_lines(res / "nl_test_briefs" / f"{m['name']}.jsonl") < n_lines(briefs)):
        return False
    return True


def blobs_of(model_dir: Path) -> set:
    return {os.path.realpath(p) for p in model_dir.rglob("*") if p.is_symlink()}


def serving() -> str:
    out = subprocess.run(["pgrep", "-af", "vllm serve"], capture_output=True, text=True).stdout
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v2")
    ap.add_argument("--results", default="results/v2")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()
    models = yaml.safe_load(open("configs/models.yaml"))
    by_hf = {}
    for m in models:
        by_hf.setdefault(m["hf"], []).append(m)
    live = serving()
    dirs = {d: blobs_of(d) for d in HUB.glob("models--*")}
    freed = 0
    for hf, ms in by_hf.items():
        d = HUB / ("models--" + hf.replace("/", "--"))
        if d not in dirs or hf in KEEP or hf in live:
            continue
        if not all(complete(m, Path(args.data), Path(args.results)) for m in ms):
            continue
        others = set().union(*(b for k, b in dirs.items() if k != d))
        own = [b for b in dirs[d] if b not in others and os.path.exists(b)]
        size = sum(os.path.getsize(b) for b in own)
        print(f"{'deleting' if args.yes else 'would delete'} {hf}: {size / 1e9:.1f} GB", flush=True)
        if args.yes:
            for b in own:
                os.remove(b)
            shutil.rmtree(d)
            del dirs[d]
            with open("runs/logs/pruned_models.jsonl", "a") as f:
                f.write(json.dumps(dict(hf=hf, gb=round(size / 1e9, 1))) + "\n")
        freed += size
    print(f"{'freed' if args.yes else 'would free'} {freed / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
