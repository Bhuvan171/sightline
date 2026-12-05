"""Download the panel in order, stopping before any download that would leave < 5 GB free on disk.

.venv-vllm/bin/python scripts/download_models.py [--only name1,name2]
Writes runs/logs/download_status.json; on a stop, also runs/logs/DOWNLOAD_STOPPED.txt with the reason.
"""
import argparse
import time
import json
import shutil
from pathlib import Path

import requests
import yaml
from huggingface_hub import snapshot_download

IGNORE = ["*.gguf", "original/*", "consolidated*", "*.pth", "*.pt", "*.onnx", "*.msgpack", "*.h5"]
MIN_FREE = 5 * 1024 ** 3


def repo_size(repo: str) -> int:
    r = requests.get(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true", timeout=60)
    r.raise_for_status()
    files = [f for f in r.json() if f.get("type") == "file"]
    keep = [f for f in files if not any(Path(f["path"]).match(p) or f["path"].startswith(p.rstrip("*"))
                                        for p in IGNORE)]
    return sum(f.get("size", 0) for f in keep)


def cached_size(repo: str) -> int:
    d = Path.home() / ".cache/huggingface/hub" / ("models--" + repo.replace("/", "--")) / "blobs"
    return sum(f.stat().st_size for f in d.glob("*") if f.is_file()) if d.exists() else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--wait", action="store_true",
                    help="when a model does not fit, wait for scored models to be pruned instead of stopping")
    ap.add_argument("--data", default="data/v2")
    ap.add_argument("--results", default="results/v2")
    args = ap.parse_args()
    import importlib.util
    spec = importlib.util.spec_from_file_location("prune", Path(__file__).with_name("prune_models.py"))
    prune = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prune)
    models = yaml.safe_load(open("configs/models.yaml"))
    if args.only:
        keep = set(args.only.split(","))
        models = [m for m in models if m["name"] in keep]
    status_path = Path("runs/logs/download_status.json")
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    for m in models:
        if m.get("lora") or prune.complete(m, Path(args.data), Path(args.results)):
            continue                                   # already scored (weights may have been pruned)
        try:
            need = repo_size(m["hf"])
        except Exception as e:  # noqa: BLE001
            status[m["name"]] = f"size lookup failed: {e!r}"
            print(m["name"], status[m["name"]], flush=True)
            continue
        have = cached_size(m["hf"])
        free = shutil.disk_usage("/").free
        waited = 0
        while args.wait and free - max(0, need - have) < MIN_FREE and waited < 4 * 3600:
            print(f"waiting for space for {m['name']}: needs {need / 1e9:.1f} GB, {free / 1e9:.1f} GB free", flush=True)
            time.sleep(600)
            waited += 600
            free = shutil.disk_usage("/").free
        if free - max(0, need - have) < MIN_FREE:
            msg = (f"STOP before {m['name']} ({m['hf']}): needs {(need - have) / 1e9:.1f} GB more, "
                   f"{free / 1e9:.1f} GB free; would leave < 5 GB.")
            Path("runs/logs/DOWNLOAD_STOPPED.txt").write_text(msg + "\n")
            status[m["name"]] = "stopped: disk"
            status_path.write_text(json.dumps(status, indent=1))
            print(msg, flush=True)
            return
        print(f"downloading {m['name']} ({need / 1e9:.1f} GB, {free / 1e9:.1f} GB free)", flush=True)
        try:
            snapshot_download(m["hf"], ignore_patterns=IGNORE)
            status[m["name"]] = f"ok ({need / 1e9:.1f} GB)"
        except Exception as e:  # noqa: BLE001
            status[m["name"]] = f"failed: {e!r}"
        status_path.write_text(json.dumps(status, indent=1))
        print(m["name"], status[m["name"]], flush=True)


if __name__ == "__main__":
    main()
