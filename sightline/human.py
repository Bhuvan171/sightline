"""Human baseline page: 150 fixed core items, answered one by one, no feedback.

.venv/bin/python -m sightline.human [--port 7860]
Open through an SSH tunnel:  ssh -L 7860:localhost:7860 <user>@hydra   then http://localhost:7860
Answers go to results/v2/nl_test/human-<name>.jsonl in the same format as model results.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

N = {("T1", "oblique"): 96, ("T1", "topdown"): 18, ("T2", "oblique"): 18, ("T4", "oblique"): 18}


def pick_items(core_path: Path, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    items = [json.loads(l) for l in open(core_path)]
    out = []
    for (q, v), n in N.items():
        pool = [it for it in items if it["main"] and it["qtype"] == q and it["variant"] == v]
        if q == "T1" and v == "oblique":        # equal per theta bin x (answer, camera sees?)
            cells = defaultdict(list)
            for it in pool:
                cells[(int(it["knobs"]["theta"] // 45.0001), it["answer"], it["knobs"]["cam_vis"])].append(it)
            per = max(1, n // max(1, len(cells)))
            for k in sorted(cells):
                lst = cells[k]
                out += [lst[i] for i in rng.permutation(len(lst))[:per]]
        else:
            out += [pool[i] for i in rng.permutation(len(pool))[:n]]
    return [out[i] for i in rng.permutation(len(out))]


def main():
    import gradio as gr

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="nl_test")
    ap.add_argument("--data", default="data/v2")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    root = Path(args.data) / args.split
    items = pick_items(root / "core.jsonl")
    out_dir = Path("results/v2") / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    def choices(it):
        if it["qtype"] == "T1":
            return ["yes", "no"]
        if it["qtype"] == "T4":
            return it["choices"]
        return None

    def show(state):
        i = state["i"]
        if i >= len(items):
            return (None, f"Done - thank you! {len(items)} answers saved.", gr.update(visible=False),
                    gr.update(visible=False), gr.update(visible=False), f"{i}/{len(items)}")
        it = items[i]
        q = it["question"].split("\nReply with")[0].split("\nList every")[0].split("\nFinish with")[0]
        ch = choices(it)
        state["t0"] = time.time()
        return (str(root / "images" / it["image"]), q,
                gr.update(choices=ch, value=None, visible=ch is not None),
                gr.update(value=[], visible=it["qtype"] == "T2"), gr.update(visible=True), f"{i + 1}/{len(items)}")

    def submit(name, radio, checks, state):
        if not name:
            raise gr.Error("Please type your name first.")
        it = items[state["i"]]
        if it["qtype"] == "T2":
            pred = ", ".join(sorted(checks)) if checks else "none"
        else:
            if radio is None:
                raise gr.Error("Pick an answer.")
            pred = radio
        rec = dict(id=it["id"], model=f"human:{name.strip().lower()}", blind=False, raw="", pred=pred,
                   correct=pred == it["answer"], answer=it["answer"], seconds=round(time.time() - state["t0"], 1))
        with open(out_dir / f"human-{name.strip().lower()}.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        state["i"] += 1
        return (*show(state), state)

    with gr.Blocks(title="SightLine human baseline") as demo:
        gr.Markdown("## SightLine: can the drone see the target?\nAnswer each question from the picture. "
                    "There is no time limit and no feedback. Your answers are saved as you go.")
        name = gr.Textbox(label="Your name (used only to label your answer file)")
        state = gr.State(dict(i=0, t0=time.time()))
        progress = gr.Markdown()
        img = gr.Image(type="filepath", height=640, interactive=False)
        q = gr.Markdown()
        radio = gr.Radio(label="Answer")
        checks = gr.CheckboxGroup(choices=["A", "B", "C", "D"], label="Targets the drone can see (none: tick nothing)")
        btn = gr.Button("Submit answer", variant="primary")
        demo.load(lambda s: (*show(s), s), [state], [img, q, radio, checks, btn, progress, state])
        btn.click(submit, [name, radio, checks, state], [img, q, radio, checks, btn, progress, state])
    demo.launch(server_name="127.0.0.1", server_port=args.port, allowed_paths=[str(root / "images")])


if __name__ == "__main__":
    main()
