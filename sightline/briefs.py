"""LLM-written incident briefs with read-back checking (the LLMs write; the solvers still decide every answer).

python -m sightline.briefs write    --split nl_test --model gemma-4-26b-a4b   # writer (served by vLLM)
python -m sightline.briefs readback --split nl_test --model qwen3-vl-8b       # a different model family
python -m sightline.briefs assemble --split nl_test                           # -> data/v2/nl_test/briefs.jsonl

A brief is kept only if the reader recovers the same target letter and drone height (+-1 m), says it does not hint
at the answer, and it contains none of the answer words. Kept briefs replace the template question; image and
answer are unchanged, so template vs brief accuracy measures sensitivity to realistic wording.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path

import numpy as np

LEAK = re.compile(r"\b(visible|invisible|hidden|blocked|obstructed|out of sight|in sight|line of sight is)\b", re.I)
ROLES = ["a stranded rescue team", "two hikers cut off by flood water", "a field medic", "a flood-gauge crew",
         "an injured farmer", "a radio relay operator", "a search dog handler", "evacuees on a farm track"]
EVENTS = ["a flash flood in the valley", "a cloudburst over the upper valley", "a landslide after heavy rain",
          "a night search after a dam-break warning", "a wildfire on the hillside", "a mudslide that cut the road"]

WRITE_PROMPT = """Write a short incident brief (2 or 3 sentences) for a drone operator during {event}, {time}.
Facts you must state exactly: a drone is hovering {agl:.0f} m above the ground at the spot marked DRONE in the
picture; {role} is at the yellow pin labelled {label}. End with one question asking whether the drone can see the
person or people at {label}. Do not say or hint whether it can (no words like visible, hidden, blocked, in sight).
Output only the brief."""

READ_PROMPT = """Read this incident brief and return JSON only, with keys:
"target_label" (the letter of the pin the question is about), "drone_altitude_m" (number), "hints_answer"
(true if the brief states or hints whether the drone can see the target, else false).

Brief: {brief}"""


def parse_readback(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def brief_ok(item: dict, rb: dict | None, brief: str) -> bool:
    if not rb or LEAK.search(brief):
        return False
    try:
        alt = float(rb.get("drone_altitude_m"))
    except (TypeError, ValueError):
        return False
    return (str(rb.get("target_label", "")).strip().upper() == item["target"]
            and abs(alt - item["knobs"]["agl"]) <= 1.0 and rb.get("hints_answer") is False)


def pick(split_dir: Path, n: int = 300, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    core = [json.loads(l) for l in open(split_dir / "core.jsonl")]
    obl = [it for it in core if it["main"] and it["qtype"] == "T1" and it["variant"] == "oblique"]
    yes = [it for it in obl if it["answer"] == "yes"]
    no = [it for it in obl if it["answer"] == "no"]
    k = n // 2
    return [yes[i] for i in rng.permutation(len(yes))[:k]] + [no[i] for i in rng.permutation(len(no))[:k]]


async def _chat(client, model, prompt, temperature):
    r = await client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}],
                                             max_tokens=400, temperature=temperature)
    return r.choices[0].message.content or ""


async def run(args):
    from openai import AsyncOpenAI
    d = Path(args.data) / args.split
    work = d / "briefs_work.jsonl"
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=300)
    sem = asyncio.Semaphore(32)
    if args.cmd == "write":
        rng = np.random.default_rng(1)
        items = pick(d)

        async def one(it):
            async with sem:
                prompt = WRITE_PROMPT.format(event=EVENTS[rng.integers(len(EVENTS))],
                                             time=f"at {rng.integers(0, 24):02d}:{rng.integers(0, 6) * 10:02d}",
                                             agl=it["knobs"]["agl"], role=ROLES[rng.integers(len(ROLES))],
                                             label=it["target"])
                return dict(id=it["id"], brief=(await _chat(client, args.model, prompt, 0.8)).strip(),
                            writer=args.model)
        recs = await asyncio.gather(*(one(it) for it in items))
        work.write_text("".join(json.dumps(r) + "\n" for r in recs))
        print(f"wrote {len(recs)} briefs")
    elif args.cmd == "readback":
        recs = [json.loads(l) for l in open(work)]

        async def one(r):
            async with sem:
                r["readback_raw"] = await _chat(client, args.model, READ_PROMPT.format(brief=r["brief"]), 0.0)
                r["reader"] = args.model
                return r
        recs = await asyncio.gather(*(one(r) for r in recs))
        work.write_text("".join(json.dumps(r) + "\n" for r in recs))
        print(f"read back {len(recs)} briefs")


def assemble(args):
    d = Path(args.data) / args.split
    items = {json.loads(l)["id"]: json.loads(l) for l in open(d / "items.jsonl")}
    kept, n = [], 0
    for l in open(d / "briefs_work.jsonl"):
        r = json.loads(l)
        n += 1
        it = items[r["id"]]
        if not brief_ok(it, parse_readback(r.get("readback_raw", "")), r["brief"]):
            continue
        ctx = it["question"].split("\nQuestion:")[0]
        rule = ("It can see a person only if the straight line between the drone and the person's eyes passes above "
                "the ground and all buildings in between. Trees do not count: ignore them.")
        q = (f"{ctx}\n{r['brief']}\n{rule}\nReply with yes or no. Finish with a final line 'Answer: yes' or "
             f"'Answer: no'.")
        kept.append(dict(it, id=it["id"] + "-brief", variant="brief", question=q, brief_of=it["id"], main=True,
                         probe=None, brief_writer=r["writer"], brief_reader=r.get("reader")))
    (d / "briefs.jsonl").write_text("".join(json.dumps(k) + "\n" for k in kept))
    print(f"kept {len(kept)} of {n} briefs ({len(kept) / max(1, n):.0%}) -> {d / 'briefs.jsonl'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["write", "readback", "assemble"])
    ap.add_argument("--split", default="nl_test")
    ap.add_argument("--data", default="data/v2")
    ap.add_argument("--model", default=None)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    args = ap.parse_args()
    if args.cmd == "assemble":
        assemble(args)
    else:
        asyncio.run(run(args))


if __name__ == "__main__":
    main()
