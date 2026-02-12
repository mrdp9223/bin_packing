#!/usr/bin/env python3
"""Run PaliGemma 2 prompt verification on one image or a folder of images."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration

DEFAULT_PROMPT = (
    "Segment the deep, stable valley suitable for a heavy metallic object, "
    "avoiding the soft yellow items."
)

DEFAULT_MODEL = "google/paligemma2-3b-pt-448"
ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PaliGemma 2 inference and save outputs for prompt effectiveness checks."
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--image", type=Path, help="Single image path.")
    source_group.add_argument(
        "--image-dir",
        type=Path,
        help="Directory of images (scanned recursively for common image extensions).",
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL, help="Hugging Face model id.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt text.")
    parser.add_argument(
        "--task-prefix",
        default="",
        help="Optional task prefix to prepend, e.g. 'answer en ' or 'segment '.",
    )
    parser.add_argument("--max-images", type=int, default=0, help="0 means all images.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--do-sample", action="store_true", help="Enable sampling.")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument(
        "--dtype",
        choices=["auto", "float16", "bfloat16", "float32"],
        default="auto",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device string (auto/cuda/cuda:0/cpu/mps).",
    )
    parser.add_argument(
        "--hf-token",
        default=os.environ.get("HF_TOKEN", ""),
        help="HF token for gated models. If omitted, uses HF login cache.",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=Path("paligemma_verify_outputs.jsonl"),
        help="Where to write JSONL outputs.",
    )
    parser.add_argument(
        "--expected-keyword",
        action="append",
        default=[],
        help="Keyword expected in output. Repeat flag for multiple keywords.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def pick_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(dtype_arg: str, device: str) -> torch.dtype:
    if dtype_arg == "float16":
        return torch.float16
    if dtype_arg == "bfloat16":
        return torch.bfloat16
    if dtype_arg == "float32":
        return torch.float32
    if device.startswith("cuda"):
        return torch.float16
    if device == "mps":
        return torch.float16
    return torch.float32


def collect_images(args: argparse.Namespace) -> list[Path]:
    if args.image is not None:
        if not args.image.exists():
            raise FileNotFoundError(f"Image not found: {args.image}")
        return [args.image]

    if args.image_dir is None or not args.image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {args.image_dir}")
    paths = [p for p in args.image_dir.rglob("*") if p.suffix.lower() in ALLOWED_EXTS]
    paths = sorted(paths)
    if args.max_images > 0:
        paths = paths[: args.max_images]
    if not paths:
        raise RuntimeError(f"No images found under {args.image_dir} with {sorted(ALLOWED_EXTS)}")
    return paths


def hf_auth_kwargs(token: str) -> dict[str, str]:
    token = token.strip()
    return {"token": token} if token else {}


def build_prompt(task_prefix: str, prompt: str) -> str:
    if not task_prefix:
        return prompt
    if task_prefix.endswith(" "):
        return f"{task_prefix}{prompt}"
    return f"{task_prefix} {prompt}"


def score_keywords(output_text: str, expected_keywords: list[str]) -> tuple[dict[str, bool], float | None]:
    if not expected_keywords:
        return {}, None
    lowered = output_text.lower()
    hits: dict[str, bool] = {}
    for kw in expected_keywords:
        key = kw.lower().strip()
        if key:
            hits[key] = key in lowered
    if not hits:
        return {}, None
    score = sum(1 for hit in hits.values() if hit) / len(hits)
    return hits, score


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    images = collect_images(args)
    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    full_prompt = build_prompt(args.task_prefix, args.prompt)

    print(f"Model: {args.model_id}")
    print(f"Device: {device} | DType: {dtype}")
    print(f"Images: {len(images)}")
    print(f"Prompt: {full_prompt}")
    print(f"Output JSONL: {args.output_jsonl}")
    if "-pt-" in args.model_id and not args.task_prefix:
        print(
            "[warn] You are using a PT checkpoint without a task prefix. "
            "For zero-shot behavior, use a MIX checkpoint and a task prefix "
            "(e.g., 'answer en ' or 'segment ')."
        )

    auth_kwargs = hf_auth_kwargs(args.hf_token)
    try:
        processor = AutoProcessor.from_pretrained(args.model_id, **auth_kwargs)
        model = PaliGemmaForConditionalGeneration.from_pretrained(
            args.model_id,
            torch_dtype=dtype,
            **auth_kwargs,
        )
    except OSError as exc:
        raise SystemExit(
            "Could not load model. PaliGemma 2 checkpoints are gated on Hugging Face.\n"
            "Run `huggingface-cli login` (or export HF_TOKEN) and request access to the model."
        ) from exc

    model.to(device)
    model.eval()

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    all_gen_ms: list[float] = []
    all_total_ms: list[float] = []
    keyword_scores: list[float] = []

    with args.output_jsonl.open("w", encoding="utf-8") as out_f:
        for idx, img_path in enumerate(images, start=1):
            image = Image.open(img_path).convert("RGB")

            t0 = time.perf_counter()
            model_inputs = processor(images=image, text=full_prompt, return_tensors="pt")
            model_inputs = {
                key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in model_inputs.items()
            }
            input_len = int(model_inputs["input_ids"].shape[-1])

            gen_kwargs = {
                "max_new_tokens": args.max_new_tokens,
                "do_sample": args.do_sample,
            }
            if args.do_sample:
                gen_kwargs["temperature"] = args.temperature
                gen_kwargs["top_p"] = args.top_p

            t1 = time.perf_counter()
            with torch.inference_mode():
                generated = model.generate(**model_inputs, **gen_kwargs)
            t2 = time.perf_counter()

            completion_ids = generated[0][input_len:]
            output_text = processor.decode(completion_ids, skip_special_tokens=True).strip()
            output_text_raw = processor.decode(completion_ids, skip_special_tokens=False).strip()
            if not output_text:
                output_text = processor.decode(generated[0], skip_special_tokens=True).strip()
            if not output_text_raw:
                output_text_raw = processor.decode(generated[0], skip_special_tokens=False).strip()

            keyword_hits, keyword_score = score_keywords(output_text, args.expected_keyword)

            total_ms = (t2 - t0) * 1000.0
            gen_ms = (t2 - t1) * 1000.0
            all_total_ms.append(total_ms)
            all_gen_ms.append(gen_ms)
            if keyword_score is not None:
                keyword_scores.append(keyword_score)

            record = {
                "index": idx,
                "image_path": str(img_path),
                "model_id": args.model_id,
                "prompt": full_prompt,
                "output_text": output_text,
                "output_text_raw": output_text_raw,
                "latency_ms_total": round(total_ms, 2),
                "latency_ms_generate": round(gen_ms, 2),
                "keyword_hits": keyword_hits,
                "keyword_score": keyword_score,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

            print(f"[{idx}/{len(images)}] {img_path}")
            print(f"  output: {output_text}")
            if output_text_raw != output_text:
                print(f"  output_raw: {output_text_raw}")
            print(
                "  latency_ms: "
                f"total={record['latency_ms_total']}, generate={record['latency_ms_generate']}"
            )
            if keyword_hits:
                print(f"  keyword_hits: {keyword_hits}")

    avg_total_ms = sum(all_total_ms) / len(all_total_ms)
    avg_gen_ms = sum(all_gen_ms) / len(all_gen_ms)
    print("\nSummary")
    print(f"  avg_total_latency_ms: {avg_total_ms:.2f}")
    print(f"  avg_generate_latency_ms: {avg_gen_ms:.2f}")
    if keyword_scores:
        avg_keyword_score = sum(keyword_scores) / len(keyword_scores)
        print(f"  avg_keyword_score: {avg_keyword_score:.3f}")
    print(f"  wrote: {args.output_jsonl}")


if __name__ == "__main__":
    main()
