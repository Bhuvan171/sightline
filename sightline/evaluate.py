"""Score a model served behind an OpenAI-compatible API (vLLM locally) on SightLine items.

python -m sightline.evaluate --items data/v1/nl_test/items.jsonl --model Qwen/Qwen3-VL-8B-Instruct \
    --base-url http://localhost:8000/v1 --out results/v1/nl_test/qwen3-vl-8b.jsonl [--blind] [--limit N]
Resumable: ids already in --out are skipped. Unparseable answers count as wrong.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import re
import time
from pathlib import Path

HEIGHTS = ("30", "60", "90", "120")
SYSTEM = ("You are answering a visual reasoning test. Reason in at most 5 short sentences, then end your reply "
          "with the final answer line exactly in the requested format.")


def _answer_line(text: str) -> str | None:
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    text = text.replace("*", "").replace("`", "")
    hits = re.findall(r"answer\s*[:：]\s*(.*)", text, flags=re.IGNORECASE)
    return hits[-1].strip() if hits else None


def parse_answer(qtype: str, text: str, choices: list[str] | None = None) -> str | None:
    line = _answer_line(text or "")
    if line is None:
        return None
    line = re.split(r"[(\[]", line)[0].strip().strip(".!\"' ")
    low = line.lower()
    if qtype == "T1":
        m = re.match(r"(yes|no)\b", low)
        return m.group(1) if m else None
    if qtype == "T2":
        letters = sorted(set(re.findall(r"\b([A-D])\b", line)))
        if letters:
            return ", ".join(letters)
        return "none" if low.startswith("none") else None
    if qtype == "T4":
        m = re.match(r"(\d+)\s*m?\b", low)
        if m:
            allowed = [c.split()[0] for c in choices if c != "none"] if choices else HEIGHTS
            return f"{m.group(1)} m" if m.group(1) in allowed else None
        return "none" if low.startswith("none") else None
    raise ValueError(qtype)


def build_messages(item: dict, data_root, blind: bool = False, system: str | None = None,
                   fold_system: bool = False) -> list[dict]:
    """fold_system: put the system text at the start of the user turn (for chat templates without a system role)."""
    content = []
    if item.get("image") and not blind:
        path = Path(data_root) / item["image"]
        mime = "image/png" if path.suffix == ".png" else "image/jpeg"
        b64 = base64.b64encode(path.read_bytes()).decode()
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
    text = f"{system}\n\n{item['question']}" if system and fold_system else item["question"]
    content.append({"type": "text", "text": text})
    msgs = [{"role": "user", "content": content}]
    return ([{"role": "system", "content": system}] if system and not fold_system else []) + msgs


async def run(args):
    from openai import AsyncOpenAI

    items = [json.loads(l) for l in open(args.items)]
    if args.main_only:
        items = [it for it in items if it.get("main") or it.get("probe")]
    if args.limit:
        items = items[: args.limit]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in open(out)}
    todo = [it for it in items if it["id"] not in done]
    data_root = Path(args.items).parent / "images"
    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=args.timeout)
    sem = asyncio.Semaphore(args.concurrency)
    extra = json.loads(args.extra_body) if args.extra_body else None
    n_done, t0 = 0, time.time()

    async def one(it, f):
        nonlocal n_done
        async with sem:
            t = time.time()
            raw, err, usage = "", None, None
            for attempt in range(3):
                try:
                    r = await client.chat.completions.create(
                        model=args.model, messages=build_messages(it, data_root, blind=args.blind,
                                                                  system=None if args.no_system else SYSTEM,
                                                                  fold_system=args.fold_system),
                        max_tokens=args.max_tokens, temperature=args.temperature, top_p=args.top_p,
                        extra_body=extra)
                    raw = r.choices[0].message.content or ""
                    reasoning = getattr(r.choices[0].message, "reasoning_content", None)
                    if reasoning and "Answer" not in raw:
                        raw = reasoning + "\n</think>\n" + raw
                    usage = r.usage.model_dump() if r.usage else None
                    err = None
                    break
                except Exception as e:     # noqa: BLE001  (network / server errors are retried, then recorded)
                    err = repr(e)
                    await asyncio.sleep(2 * (attempt + 1))
            pred = parse_answer(it["qtype"], raw, it.get("choices"))
            rec = dict(id=it["id"], model=args.run_name or args.model, blind=args.blind, raw=raw, pred=pred,
                       correct=pred == it["answer"], answer=it["answer"], error=err, usage=usage,
                       seconds=round(time.time() - t, 2))
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n_done += 1
            if n_done % 50 == 0:
                print(f"{n_done}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)

    with open(out, "a") as f:
        await asyncio.gather(*(one(it, f) for it in todo))
    recs = [json.loads(l) for l in open(out)]
    acc = sum(r["correct"] for r in recs) / max(1, len(recs))
    unparsed = sum(r["pred"] is None for r in recs) / max(1, len(recs))
    print(f"{args.run_name or args.model}: n={len(recs)} acc={acc:.3f} unparsed={unparsed:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--no-system", action="store_true", help="omit the short-reasoning system prompt")
    ap.add_argument("--fold-system", action="store_true", help="send the system prompt inside the user turn")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--extra-body", default=None, help="JSON passed as extra_body (e.g. chat_template_kwargs)")
    ap.add_argument("--blind", action="store_true", help="drop the image (language-prior baseline)")
    ap.add_argument("--main-only", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
