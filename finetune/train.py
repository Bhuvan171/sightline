"""LoRA fine-tune of Qwen3-VL-8B on SightLine SFT records (finetune/make_sft.py output).

.venv-train/bin/python finetune/train.py --data data/v1/train/sft.jsonl --images data/v1/train/images \
    --out runs/ft/qwen3vl8b-sightline [--qlora] [--max-steps 50]
Only the assistant turn is trained (labels masked elsewhere). Vision tower frozen; LoRA on the language model.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer, TrainingArguments

SYSTEM = ("You are answering a visual reasoning test. Reason in at most 5 short sentences, then end your reply "
          "with the final answer line exactly in the requested format.")   # same as sightline.evaluate.SYSTEM


class SFTData(torch.utils.data.Dataset):
    def __init__(self, path):
        self.recs = [json.loads(l) for l in open(path)]

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        return self.recs[i]


class Collator:
    def __init__(self, processor, images_dir):
        self.p = processor
        self.images_dir = Path(images_dir)
        self.im_start = processor.tokenizer.convert_tokens_to_ids("<|im_start|>")

    def __call__(self, batch):
        texts, images = [], []
        for r in batch:
            msgs = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": r["messages"][0]["content"]}]},
                    {"role": "assistant", "content": [{"type": "text", "text": r["messages"][1]["content"]}]}]
            texts.append(self.p.apply_chat_template(msgs, tokenize=False))
            images.append([Image.open(self.images_dir / r["image"]).convert("RGB")])
        enc = self.p(text=texts, images=images, padding=True, return_tensors="pt")
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        for row in range(labels.shape[0]):
            starts = (enc["input_ids"][row] == self.im_start).nonzero().flatten()
            cut = int(starts[-1]) + 3               # <|im_start|> assistant \n
            labels[row, :cut] = -100
        enc["labels"] = labels
        return enc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--data", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    processor = AutoProcessor.from_pretrained(args.base)
    processor.tokenizer.padding_side = "right"
    kw = dict(torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    if args.qlora:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                        bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForImageTextToText.from_pretrained(args.base, device_map={"": 0}, **kw)
    for n, prm in model.named_parameters():
        prm.requires_grad = False
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    data = SFTData(args.data)
    collator = Collator(processor, args.images)
    targs = TrainingArguments(
        output_dir=args.out, per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum,
        num_train_epochs=args.epochs, max_steps=args.max_steps, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_steps=min(50, max(1, args.max_steps // 10)) if args.max_steps > 0 else 50, bf16=True, logging_steps=10, save_steps=250, save_total_limit=4, report_to=[],
        dataloader_num_workers=4, remove_unused_columns=False, seed=args.seed)
    Trainer(model=model, args=targs, train_dataset=data, data_collator=collator).train()
    model.save_pretrained(Path(args.out) / "final")
    processor.save_pretrained(Path(args.out) / "final")


if __name__ == "__main__":
    main()
