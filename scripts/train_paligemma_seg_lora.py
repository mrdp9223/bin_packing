#!/usr/bin/env python3
"""LoRA fine-tuning for PaliGemma segmentation token prediction.

Training data format (JSONL):
  {"image": "...png", "prefix": "segment ...", "suffix": "<loc...><seg...>"}
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration, Trainer, TrainingArguments


class SegJsonlDataset(Dataset):
    def __init__(self, jsonl_path: Path):
        self.items: list[dict] = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.items.append(json.loads(line))
        if not self.items:
            raise RuntimeError(f"No items in {jsonl_path}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        it = self.items[idx]
        image = Image.open(it["image"]).convert("RGB")
        return {"image": image, "prefix": it["prefix"], "suffix": it["suffix"]}


@dataclass
class SegDataCollator:
    processor: any

    def __call__(self, batch: list[dict]) -> dict[str, torch.Tensor]:
        images = [x["image"] for x in batch]
        prefixes = [x["prefix"] for x in batch]
        suffixes = [x["suffix"] for x in batch]
        model_inputs = self.processor(
            images=images,
            text=prefixes,
            suffix=suffixes,
            return_tensors="pt",
            padding="longest",
            truncation=True,
        )
        return model_inputs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LoRA fine-tune PaliGemma for segmentation output.")
    p.add_argument("--train-jsonl", type=Path, required=True)
    p.add_argument("--val-jsonl", type=Path, required=True)
    p.add_argument("--model-id", default="google/paligemma2-3b-pt-448")
    p.add_argument("--output-dir", type=Path, default=Path("outputs/paligemma_seg_lora"))
    p.add_argument("--hf-token", default="")
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--epochs", type=float, default=5.0)
    p.add_argument("--per-device-train-batch-size", type=int, default=2)
    p.add_argument("--per-device-eval-batch-size", type=int, default=2)
    p.add_argument("--gradient-accumulation-steps", type=int, default=8)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--eval-steps", type=int, default=100)
    p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--save-total-limit", type=int, default=2)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument(
        "--lora-target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated module names for LoRA.",
    )
    p.add_argument(
        "--report-to",
        default="none",
        help="Comma list for Trainer report_to (e.g. none,wandb).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_ds = SegJsonlDataset(args.train_jsonl)
    val_ds = SegJsonlDataset(args.val_jsonl)

    hf_kwargs = {"token": args.hf_token.strip()} if args.hf_token.strip() else {}
    processor = AutoProcessor.from_pretrained(args.model_id, **hf_kwargs)
    model = PaliGemmaForConditionalGeneration.from_pretrained(args.model_id, **hf_kwargs)

    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise RuntimeError(
            "peft is required for LoRA training. Install with: pip install peft"
        ) from exc

    target_modules = [m.strip() for m in args.lora_target_modules.split(",") if m.strip()]
    report_to = [x.strip() for x in args.report_to.split(",") if x.strip()]
    if report_to == ["none"] or not report_to:
        report_to = "none"
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    train_args = TrainingArguments(
        output_dir=str(args.output_dir),
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        max_grad_norm=args.max_grad_norm,
        seed=args.seed,
        bf16=args.bf16,
        fp16=args.fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        dataloader_num_workers=4,
        remove_unused_columns=False,
        evaluation_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=report_to,
        label_names=["labels"],
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=SegDataCollator(processor=processor),
    )

    trainer.train()
    trainer.save_model(str(args.output_dir / "best_adapter"))
    processor.save_pretrained(str(args.output_dir / "best_adapter"))
    print(f"Saved adapter to {args.output_dir / 'best_adapter'}")


if __name__ == "__main__":
    main()
