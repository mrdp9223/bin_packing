#!/usr/bin/env python3
"""Evaluate PaliGemma segmentation output on JSONL val set."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration

from paligemma_seg_codec import PaliGemmaSegCodec, loc_tokens_to_bbox_xyxy

LOC_RE = re.compile(r"<loc(\d{4})>")
SEG_RE = re.compile(r"<seg(\d{3})>")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate segmentation token quality + mask IoU.")
    p.add_argument("--val-jsonl", type=Path, required=True)
    p.add_argument("--model-id", default="")
    p.add_argument("--adapter-path", type=Path, default=None, help="LoRA adapter dir (optional).")
    p.add_argument("--base-model-id", default="google/paligemma2-3b-pt-448")
    p.add_argument("--hf-token", default="")
    p.add_argument("--vae-path", type=Path, default=Path("vae-oid.npz"))
    p.add_argument("--output-json", type=Path, default=Path("outputs/paligemma_seg_eval.json"))
    p.add_argument("--device", default="auto")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--save-samples", type=int, default=20)
    return p.parse_args()


def pick_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_pred_tokens(text: str) -> tuple[list[int], list[int]]:
    loc = [int(x) for x in LOC_RE.findall(text)[:4]]
    seg = [int(x) for x in SEG_RE.findall(text)[:16]]
    return loc, seg


def build_mask_from_tokens(codec: PaliGemmaSegCodec, loc_tokens: list[int], seg_tokens: list[int], w: int, h: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if len(loc_tokens) != 4 or len(seg_tokens) != 16:
        return mask
    x1, y1, x2, y2 = loc_tokens_to_bbox_xyxy(loc_tokens, width=w, height=h)
    if x2 <= x1 or y2 <= y1:
        return mask
    m64 = codec.decode_seg_tokens_64(seg_tokens)
    crop = np.array(
        Image.fromarray((m64 * 255).astype(np.uint8), mode="L").resize(
            (x2 - x1, y2 - y1), resample=Image.Resampling.BILINEAR
        ),
        dtype=np.uint8,
    )
    mask[y1:y2, x1:x2] = (crop > 127).astype(np.uint8)
    return mask


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ai = a.astype(bool)
    bi = b.astype(bool)
    inter = float((ai & bi).sum())
    union = float((ai | bi).sum())
    return inter / union if union > 0 else 0.0


def main() -> None:
    args = parse_args()
    device = pick_device(args.device)

    model_id = args.model_id.strip()
    if not model_id:
        model_id = args.base_model_id
    hf_kwargs = {"token": args.hf_token.strip()} if args.hf_token.strip() else {}

    processor = AutoProcessor.from_pretrained(args.base_model_id if args.adapter_path else model_id, **hf_kwargs)
    model = PaliGemmaForConditionalGeneration.from_pretrained(model_id, **hf_kwargs)

    if args.adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.adapter_path))

    model.to(device)
    model.eval()
    codec = PaliGemmaSegCodec(args.vae_path, device="cpu")

    rows = [json.loads(x) for x in args.val_jsonl.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not rows:
        raise RuntimeError("Empty val set")

    valid_count = 0
    loc_mae_vals = []
    seg_acc_vals = []
    iou_vals = []
    sample_rows = []

    for idx, row in enumerate(rows):
        image = Image.open(row["image"]).convert("RGB")
        w, h = image.size
        prompt = row["prefix"]
        gt_loc = [int(x) for x in row.get("loc_tokens", [])[:4]]
        gt_seg = [int(x) for x in row.get("seg_tokens", [])[:16]]

        inp = processor(images=image, text=prompt, return_tensors="pt")
        inp = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inp.items()}
        input_len = int(inp["input_ids"].shape[-1])
        with torch.inference_mode():
            out = model.generate(**inp, max_new_tokens=args.max_new_tokens, do_sample=False)
        pred_raw = processor.decode(out[0][input_len:], skip_special_tokens=False).strip()
        pred_loc, pred_seg = parse_pred_tokens(pred_raw)

        valid = len(pred_loc) == 4 and len(pred_seg) == 16
        valid_count += int(valid)

        if valid and len(gt_loc) == 4:
            loc_mae_vals.append(float(np.mean(np.abs(np.array(pred_loc) - np.array(gt_loc)))))
        if valid and len(gt_seg) == 16:
            seg_acc_vals.append(float(np.mean(np.array(pred_seg) == np.array(gt_seg))))

        if valid and len(gt_loc) == 4 and len(gt_seg) == 16:
            pred_mask = build_mask_from_tokens(codec, pred_loc, pred_seg, w=w, h=h)
            gt_mask = build_mask_from_tokens(codec, gt_loc, gt_seg, w=w, h=h)
            iou_vals.append(iou(pred_mask, gt_mask))

        if idx < args.save_samples:
            sample_rows.append(
                {
                    "index": idx,
                    "scene_id": row.get("scene_id", ""),
                    "prompt": prompt,
                    "pred_raw": pred_raw,
                    "pred_loc": pred_loc,
                    "pred_seg_first8": pred_seg[:8],
                    "gt_loc": gt_loc,
                    "gt_seg_first8": gt_seg[:8],
                    "valid": valid,
                }
            )

    metrics = {
        "num_samples": len(rows),
        "valid_format_rate": valid_count / float(len(rows)),
        "loc_mae_tokens": float(np.mean(loc_mae_vals)) if loc_mae_vals else None,
        "seg_token_acc": float(np.mean(seg_acc_vals)) if seg_acc_vals else None,
        "mean_iou": float(np.mean(iou_vals)) if iou_vals else None,
    }

    payload = {"metrics": metrics, "samples": sample_rows}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"wrote: {args.output_json}")


if __name__ == "__main__":
    main()
