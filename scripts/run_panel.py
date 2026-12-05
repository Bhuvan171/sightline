"""Run the model panel: for each downloaded model, start vLLM, score every eval split, stop vLLM.

.venv/bin/python scripts/run_panel.py [--only a,b] [--splits nl_test,him_test] [--core]
Results: results/v2/<split>/<model>.jsonl (resumable). Server logs: runs/logs/serve_*.log.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import requests
import yaml

PORT = 8000
BRIEF_WRITER, BRIEF_READER = "gemma-4-26b-a4b", "mistral-small-3.2-24b"   # different model families
MIN_FRAC = {"bf16": 0.28, "fp8": 0.28, "awq-4bit": 0.26, "int4": 0.30, "bf16+LoRA": 0.30}   # of the 80 GB card


def gpu_free_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.split()[0])


def cached(repo: str) -> bool:
    """Fully downloaded: a snapshot with config.json, every weight shard present, and no partial downloads."""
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
    if m.get("lora"):   # requests use the adapter's name; the base model is served under <name>-base
        extra = (f"--served-model-name {m['name']}-base --enable-lora --max-lora-rank 16 "
                 f"--lora-modules {m['name']}={m['lora']} " + m.get("args", ""))
    subprocess.run(["scripts/serve.sh", m["hf"], str(PORT), f"{frac:.2f}"] + extra.split(), timeout=1900)
    return server_up()


DATA = "data/v2"


def _brief_step(m: dict, rec: dict):
    py = [".venv/bin/python", "-m", "sightline.briefs"]
    work = Path(DATA) / "nl_test/briefs_work.jsonl"
    if m["name"] == BRIEF_WRITER and not work.exists():
        r = subprocess.run(py + ["write", "--data", DATA, "--model", m["name"]], capture_output=True, text=True)
        rec["briefs_write"] = (r.stdout or r.stderr)[-300:]
    elif m["name"] == BRIEF_READER and work.exists() and not (Path(DATA) / "nl_test/briefs.jsonl").exists():
        r = subprocess.run(py + ["readback", "--data", DATA, "--model", m["name"]], capture_output=True, text=True)
        r2 = subprocess.run(py + ["assemble", "--data", DATA], capture_output=True, text=True)
        rec["briefs_read"] = (r.stdout + r2.stdout or r.stderr + r2.stderr)[-300:]
    print(m["name"], {k: v for k, v in rec.items() if k.startswith("briefs")}, flush=True)


def _run_evals(m: dict, todo, rec: dict):
    if m["name"] in (BRIEF_WRITER, BRIEF_READER):
        _brief_step(m, rec)
    think = m.get("think", False)
    for items, out in todo:
        cmd = [".venv/bin/python", "-m", "sightline.evaluate", "--items", str(items), "--model", m["name"],
               "--run-name", m["name"], "--out", str(out), "--concurrency", "48" if think else "32",
               "--max-tokens", "8192" if think else "1024"]   # 4096 cut off 95 % of thinking replies on the text items
        if think:
            cmd += ["--temperature", "0.6", "--top-p", "0.95"]
        if m.get("fold_system"):
            cmd += ["--fold-system"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        rec[str(out)] = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]
        print(m["name"], rec[str(out)], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--splits", default="nl_test,him_test")
    ap.add_argument("--data", default="data/v2")
    ap.add_argument("--results", default="results/v2")
    ap.add_argument("--max-frac", type=float, default=0.55)
    ap.add_argument("--core", action="store_true", help="use <split>/core.jsonl instead of items.jsonl")
    args = ap.parse_args()
    global DATA
    DATA = args.data
    models = yaml.safe_load(open("configs/models.yaml"))
    if args.only:
        keep = args.only.split(",")
        models = [m for m in models if m["name"] in keep]
    log = Path("runs/logs/panel_status.jsonl")
    for m in models:
        if m.get("skip_panel"):                 # scored by its own script (scripts/mix_pipeline.sh)
            continue
        if not cached(m["hf"]) or (m.get("lora") and not Path(m["lora"]).exists()):
            print("not available yet:", m["name"], flush=True)
            continue
        todo = []
        briefs = Path(args.data) / "nl_test" / "briefs.jsonl"
        if briefs.exists() and not m.get("think"):
            out = Path(args.results) / "nl_test_briefs" / f"{m['name']}.jsonl"
            n_done = sum(1 for _ in open(out)) if out.exists() else 0
            if n_done < sum(1 for _ in open(briefs)):
                todo.append((briefs, out))
        work = Path(args.data) / "nl_test" / "briefs_work.jsonl"
        brief_job = (m["name"] == BRIEF_WRITER and not work.exists()) or \
            (m["name"] == BRIEF_READER and work.exists() and not briefs.exists())
        for split in args.splits.split(","):
            name = ("core_small.jsonl" if m.get("think") else "core.jsonl") if args.core else "items.jsonl"
            items = Path(args.data) / split / name
            out = Path(args.results) / split / f"{m['name']}.jsonl"
            n_items = sum(1 for _ in open(items))
            n_done = sum(1 for _ in open(out)) if out.exists() else 0
            if n_done < n_items:
                todo.append((items, out))
        if not todo and not brief_job:
            continue
        served = None
        if server_up():
            try:
                served = [d["id"] for d in requests.get(f"http://localhost:{PORT}/v1/models", timeout=5).json()["data"]]
            except Exception:  # noqa: BLE001
                served = None
        if served and m["name"] in served:      # already serving this model: reuse it
            print("reusing running server for", m["name"], flush=True)
            ok, frac, t0 = True, -1.0, time.time()
            rec = dict(model=m["name"], frac=frac, started=ok)
            _run_evals(m, todo, rec)
            stop_server()
            rec["minutes"] = round((time.time() - t0) / 60, 1)
            with open(log, "a") as f:
                f.write(json.dumps(rec) + "\n")
            continue
        if server_up():
            stop_server()
        need = MIN_FRAC.get(m.get("precision", "bf16"), 0.28)
        for _ in range(30):                      # wait up to 30 min for enough free GPU memory
            frac = min(args.max_frac, (gpu_free_mib() - 2000) / 81920)
            if frac >= need:
                break
            time.sleep(60)
        if frac < need:
            print(f"skip {m['name']} this pass: GPU share {frac:.2f} < {need}", flush=True)
            continue
        t0 = time.time()
        ok = start_server(m, frac)
        rec = dict(model=m["name"], frac=round(frac, 2), started=ok)
        if ok:
            _run_evals(m, todo, rec)
        stop_server()
        rec["minutes"] = round((time.time() - t0) / 60, 1)
        with open(log, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
