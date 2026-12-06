"""Run the cached vLLM model panel from configs/models.yaml on SightLine, then build baselines & report.

.venv/bin/python scripts/sar_panel.py [--only qwen3-vl-8b,gemma-4-26b-a4b] [--skip-think] [--data data/sar]
Results: results/sar/<model>.jsonl (resumable). Report: site/index.html.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import requests
import yaml

PORT = 8000
MIN_FRAC = {"bf16": 0.28, "fp8": 0.28, "awq-4bit": 0.26, "int4": 0.30}


def gpu_free_mib() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
    ).stdout
    return int(out.split()[0])


def cached(repo: str) -> bool:
    """True if a HuggingFace snapshot is fully cached locally."""
    root = Path.home() / ".cache/huggingface/hub" / ("models--" + repo.replace("/", "--"))
    snaps = sorted((root / "snapshots").glob("*/config.json"))
    if not snaps or any((root / "blobs").glob("*.incomplete")):
        return False
    snap = snaps[0].parent
    idx = snap / "model.safetensors.index.json"
    if idx.exists():
        return all((snap / shard).exists() for shard in set(json.load(open(idx))["weight_map"].values()))
    return any(snap.glob("*.safetensors"))


def server_up() -> bool:
    try:
        return requests.get(f"http://localhost:{PORT}/v1/models", timeout=3).ok
    except requests.RequestException:
        return False


def stop_server():
    subprocess.run(["tmux", "send-keys", "-t", "sightline:serve", "C-c"], capture_output=True)
    for _ in range(60):
        if not server_up():
            break
        time.sleep(2)
    time.sleep(8)


def start_server(m: dict, frac: float) -> bool:
    extra = f"--served-model-name {m['name']} " + m.get("args", "")
    subprocess.run(["scripts/serve.sh", m["hf"], str(PORT), f"{frac:.2f}"] + extra.split(), timeout=1900)
    return server_up()


def main():
    ap = argparse.ArgumentParser(description="Score cached vLLM models on SightLine and refresh report.")
    ap.add_argument("--only", default=None, help="Comma-separated model names from configs/models.yaml.")
    ap.add_argument("--data", default="data/sar")
    ap.add_argument("--results", default="results/sar")
    ap.add_argument("--max-frac", type=float, default=0.55)
    ap.add_argument("--skip-think", action="store_true", help="Skip slower reasoning models when short on time.")
    args = ap.parse_args()

    items_path = Path(args.data) / "items.jsonl"
    if not items_path.exists():
        raise FileNotFoundError(f"{items_path} not found. Run sightline.sar_build first.")
    target_ids = {json.loads(l)["id"] for l in open(items_path) if l.strip()}
    Path(args.results).mkdir(parents=True, exist_ok=True)
    Path("runs/logs").mkdir(parents=True, exist_ok=True)

    models = yaml.safe_load(open("configs/models.yaml"))
    if args.only:
        keep = {x.strip() for x in args.only.split(",") if x.strip()}
        models = [m for m in models if m["name"] in keep]

    for m in models:
        name = m["name"]
        if args.skip_think and m.get("think"):
            print(f"skip thinking model: {name}", flush=True)
            continue
        if not cached(m["hf"]):
            print(f"not cached locally: {name}", flush=True)
            continue

        out_path = Path(args.results) / f"{name}.jsonl"
        done_ids = {json.loads(l)["id"] for l in open(out_path) if l.strip()} if out_path.exists() else set()
        if target_ids.issubset(done_ids):
            print(f"already complete: {name}", flush=True)
            continue

        need = MIN_FRAC.get(m.get("precision", "bf16"), 0.28)
        free = gpu_free_mib()
        frac = min(args.max_frac, max(need, (free - 4000) / 81920))
        if (free - 4000) / 81920 < need:
            print(f"skip {name}: free GPU {free} MiB too low for {need:.2f}", flush=True)
            continue

        print(f"=== Starting {name} (gpu_frac={frac:.2f}) ===", flush=True)
        try:
            ok = start_server(m, frac)
            if not ok:
                print(f"server failed to start for {name}", flush=True)
                continue
            think = bool(m.get("think", False))
            cmd = [
                sys.executable,
                "-m",
                "sightline.sar_eval",
                "--provider",
                "local",
                "--model",
                name,
                "--run-name",
                name,
                "--items",
                str(items_path),
                "--out",
                str(out_path),
                "--concurrency",
                "32",
                "--max-tokens",
                "4096" if think else "1024",
            ]
            if think:
                cmd += ["--temperature", "0.6", "--top-p", "0.95"]
            if m.get("fold_system"):
                cmd += ["--fold-system"]
            subprocess.run(cmd, check=False)
        finally:
            stop_server()

    subprocess.run(
        [sys.executable, "-m", "sightline.sar_metrics", "--items", str(items_path), "--out-dir", args.results],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "sightline.sar_report",
            "--data",
            args.data,
            "--results",
            args.results,
            "--out",
            "site/index.html",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
