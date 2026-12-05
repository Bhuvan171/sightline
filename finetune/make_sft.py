"""Turn SightLine training items into chat records whose answers carry a short, solver-written reason.

python -m finetune.make_sft --items data/v2/train/items.jsonl --scenes data/v2/train/scenes.jsonl \
    --out data/v2/train/sft.jsonl
The reason states only solver facts: the height the drone needs (rounded to 5 m), what decides it (terrain,
trees or a building) and roughly where along the line it is (nearest 10 %).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BLOCKER = {"terrain": "the rising ground", "trees": "the rising ground", "building": "a building"}


def _r5(x: float) -> int:
    return int(5 * round(x / 5))


def _cause(t: dict) -> str:
    return (f"{BLOCKER.get(t['block_type'], 'the ground')} about {int(10 * round(10 * t['block_frac']))}% of the "
            f"way from {t['label']} to the drone")


def _t1(t: dict, agl: float) -> tuple[str, str]:
    if _r5(t["h_star"]) <= 0:
        return f"Nothing between the drone and {t['label']} rises into the line of sight, so the line is clear.", "yes"
    need = _r5(t["h_star"])
    if agl > t["h_star"]:
        return (f"To see {t['label']} the drone must be higher than about {need} m, because of {_cause(t)}. "
                f"At {agl:.0f} m it is above that, so the line is clear."), "yes"
    return (f"To see {t['label']} the drone must be higher than about {need} m, because of {_cause(t)}. "
            f"At {agl:.0f} m it is below that, so the line is cut."), "no"


def reason_text(item: dict, scene: dict) -> str:
    tg = {t["label"]: t for t in scene["targets"]}
    agl = item["knobs"]["agl"]
    if item["qtype"] == "T1":
        text, _ = _t1(tg[item["target"]], agl)
    elif item["qtype"] == "T2":
        parts = []
        for lab in "ABCD":
            if lab in tg:
                t = tg[lab]
                ok = agl > t["h_star"]
                need = "nothing in the way" if _r5(t["h_star"]) <= 0 else f"needs more than about {_r5(t['h_star'])} m"
                parts.append(f"{lab}: {'seen' if ok else 'not seen'} ({need})")
        text = "; ".join(parts) + "."
    elif item["qtype"] == "T4":
        t = tg[item["target"]]
        need = _r5(t["h_star"])
        if need <= 0:
            text = (f"Nothing between the drone and {t['label']} rises into the line of sight, so the lowest listed "
                    f"height already works.")
        elif item["answer"] == "none":
            text = (f"The drone needs more than about {need} m to see {t['label']}, because of {_cause(t)}; none of "
                    f"the listed heights is enough.")
        else:
            text = (f"The drone needs more than about {need} m to see {t['label']}, because of {_cause(t)}; the "
                    f"lowest listed height above that is {item['answer']}.")
    else:
        raise ValueError(item["qtype"])
    return f"{text}\nAnswer: {item['answer']}"


def make_records(items_path, scenes_path, test_tiles: list[str]) -> list[dict]:
    scenes = {}
    for l in open(scenes_path):
        s = json.loads(l)
        scenes[s["scene_id"]] = s
    out = []
    for l in open(items_path):
        it = json.loads(l)
        if not str(it.get("split", "")).endswith("train") or any(it["patch"].startswith(t) for t in test_tiles):
            continue
        assert not it["patch"].startswith("chamoli"), "Chamoli is the held-out test region"
        if it["variant"] == "text" or it["scene_id"] not in scenes:
            continue
        out.append(dict(id=it["id"], image=it["image"], qtype=it["qtype"], answer=it["answer"],
                        messages=[dict(role="user", content=it["question"]),
                                  dict(role="assistant", content=reason_text(it, scenes[it["scene_id"]]))]))
    return out


def main():
    import yaml
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/v2.yaml")
    args = ap.parse_args()
    test_tiles = yaml.safe_load(open(args.config))["regions"]["nl"]["tiles_test"]
    recs = make_records(args.items, args.scenes, test_tiles)
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in recs))
    print(f"{len(recs)} records -> {args.out}")


if __name__ == "__main__":
    main()
