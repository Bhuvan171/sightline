"""Evaluate frontier multimodal models via OpenRouter (or OpenAI/Gemini/local vLLM) on SightLine SAR.

export OPENROUTER_API_KEY=...
python -m sightline.sar_eval --provider openrouter --model openai/gpt-4o \
    --items data/sar/items.jsonl --out results/sar/gpt-4o.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import time
from pathlib import Path

from sightline.sar_metrics import grade_item, parse_sar_answer

PROVIDERS = {
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "local": ("http://localhost:8000/v1", "OPENAI_API_KEY"),
}

SYSTEM = (
    "You are evaluating a top-down aerial drone image for early-stage forest fire detection. "
    "Reason concisely in at most 4 short sentences, then end your response with the final answer line in the exact "
    "requested format."
)


def build_sar_messages(
    item: dict,
    data_root: Path,
    system: str = SYSTEM,
    fold_system: bool = False,
) -> list[dict]:
    """Build OpenAI-compatible multimodal chat payload with base64-encoded image."""
    img_path = Path(data_root) / item["image"]
    mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    text = f"{system}\n\n{item['question']}" if (system and fold_system) else item["question"]
    user_msg = {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            {"type": "text", "text": text},
        ],
    }
    return ([user_msg] if (fold_system or not system) else [{"role": "system", "content": system}, user_msg])


async def evaluate_sar(args) -> Path:
    from openai import AsyncOpenAI

    base_url, env_var = PROVIDERS[args.provider]
    if args.base_url:
        base_url = args.base_url
    api_key = args.api_key or os.environ.get(env_var) or ("EMPTY" if args.provider == "local" else None)
    if not api_key:
        raise RuntimeError(f"Missing API key: set {env_var} in your environment or pass --api-key.")

    items_path = Path(args.items)
    data_root = Path(args.data_dir) if args.data_dir else items_path.parent
    items = [json.loads(l) for l in open(items_path)]
    if args.qtypes:
        keep = {q.strip().upper() for q in args.qtypes.split(",") if q.strip()}
        items = [it for it in items if it["qtype"] in keep]
    if args.limit:
        items = items[: args.limit]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if out.exists():
        done = {json.loads(l)["id"] for l in open(out) if l.strip()}
    todo = [it for it in items if it["id"] not in done]
    print(f"Evaluating {len(todo)}/{len(items)} items with {args.model} via {args.provider} ({base_url})")

    headers = {"HTTP-Referer": "https://github.com/Bhuvan171/sightline", "X-Title": "SightLine-SAR"} if args.provider == "openrouter" else None
    client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=args.timeout, default_headers=headers)
    sem = asyncio.Semaphore(args.concurrency)
    n_done, t0 = 0, time.time()

    async def one(it: dict, f):
        nonlocal n_done
        async with sem:
            t = time.time()
            raw, err, usage = "", None, None
            for attempt in range(4):
                try:
                    kwargs = dict(
                        model=args.model,
                        messages=build_sar_messages(it, data_root, fold_system=args.fold_system),
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                    )
                    if args.top_p is not None:
                        kwargs["top_p"] = args.top_p
                    resp = await client.chat.completions.create(**kwargs)
                    raw = resp.choices[0].message.content or ""
                    reasoning = getattr(resp.choices[0].message, "reasoning_content", None)
                    if reasoning and "Answer" not in raw:
                        raw = reasoning + "\n</think>\n" + raw
                    usage = resp.usage.model_dump() if resp.usage else None
                    err = None
                    break
                except Exception as exc:  # noqa: BLE001
                    err = repr(exc)
                    await asyncio.sleep(min(30, 2 ** (attempt + 1)))
            pred = parse_sar_answer(it["qtype"], raw)
            grade = grade_item(it, pred)
            rec = dict(
                id=it["id"],
                model=args.run_name or args.model,
                raw=raw,
                pred=pred,
                correct=grade["correct"],
                answer=it["answer"],
                grade=grade,
                error=err,
                usage=usage,
                seconds=round(time.time() - t, 2),
            )
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n_done += 1
            if n_done % 10 == 0 or n_done == len(todo):
                print(f"  {n_done}/{len(todo)} done ({time.time() - t0:.1f}s)", flush=True)

    with open(out, "a") as f:
        await asyncio.gather(*(one(it, f) for it in todo))
    return out


def main():
    ap = argparse.ArgumentParser(description="Evaluate frontier VLMs via OpenRouter/OpenAI/Gemini/vLLM on SightLine SAR.")
    ap.add_argument("--provider", choices=list(PROVIDERS), default="openrouter")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--items", default="data/sar/items.jsonl")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--qtypes", default="S1,S2,S3")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--fold-system", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=float, default=120.0)
    args = ap.parse_args()
    asyncio.run(evaluate_sar(args))


if __name__ == "__main__":
    main()
