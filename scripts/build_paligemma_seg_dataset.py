#!/usr/bin/env python3
"""Build PaliGemma segmentation fine-tuning dataset from generated scenes.

Produces JSONL files with records:
{
  "image": "path/to/rgb_topdown_vlm.png",
  "prefix": "segment ...",
  "suffix": "<loc....><loc....><loc....><loc....><seg...>*16",
  "bbox_xyxy": [x1, y1, x2, y2],
  "mask_pixels": 1234,
  "scene_id": "mujoco_scene_001",
  "target_type": "fragile|void"
}
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

from paligemma_seg_codec import PaliGemmaSegCodec, letterbox_mask_native_to_target, maybe_download_vae


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build segmentation fine-tune JSONL for PaliGemma.")
    p.add_argument("--scenes-root", type=Path, default=Path("generated"))
    p.add_argument("--scene-glob", default="mujoco_scene_*")
    p.add_argument("--image-rel", default="bin/rgb_topdown_vlm.png")
    p.add_argument("--native-rgb-rel", default="bin/rgb_topdown.png")
    p.add_argument("--fragile-rel", default="bin/fragile_mask.npy")
    p.add_argument("--hbin-rel", default="bin/H_bin.npy")
    p.add_argument(
        "--target-type",
        choices=["fragile", "void"],
        default="fragile",
        help="`fragile` targets yellow objects; `void` creates weak-label valley mask.",
    )
    p.add_argument(
        "--prompt",
        default="segment yellow objects",
        help="Prefix prompt to train on. For void use report-style prompt.",
    )
    p.add_argument(
        "--void-quantile",
        type=float,
        default=0.35,
        help="For target-type=void, keep lowest-height quantile as candidate voids.",
    )
    p.add_argument(
        "--min-mask-pixels",
        type=int,
        default=200,
        help="Skip samples with fewer target pixels than this threshold.",
    )
    p.add_argument("--vae-path", type=Path, default=Path("vae-oid.npz"))
    p.add_argument("--auto-download-vae", action="store_true")
    p.add_argument("--codec-device", default="cpu")
    p.add_argument("--output-dir", type=Path, default=Path("data/paligemma_seg"))
    p.add_argument("--train-file", default="train.jsonl")
    p.add_argument("--val-file", default="val.jsonl")
    p.add_argument("--all-file", default="all.jsonl")
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_scene_mask(
    scene_dir: Path,
    target_type: str,
    fragile_rel: str,
    hbin_rel: str,
    void_quantile: float,
    target_h: int,
    target_w: int,
) -> np.ndarray:
    fragile = np.load(scene_dir / fragile_rel).astype(np.uint8)
    if target_type == "fragile":
        mask_native = fragile
    elif target_type == "void":
        h_bin = np.load(scene_dir / hbin_rel).astype(np.float32)
        valid = np.isfinite(h_bin)
        q = np.quantile(h_bin[valid], void_quantile) if valid.any() else 0.0
        mask_native = ((h_bin <= q) & valid & (fragile == 0)).astype(np.uint8)
    else:
        raise ValueError(target_type)

    return letterbox_mask_native_to_target(mask_native, target_h=target_h, target_w=target_w)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    if not args.vae_path.exists():
        if args.auto_download_vae:
            maybe_download_vae(args.vae_path)
        else:
            raise FileNotFoundError(f"Missing {args.vae_path}. Use --auto-download-vae.")

    codec = PaliGemmaSegCodec(args.vae_path, device=args.codec_device)
    scene_dirs = sorted([p for p in args.scenes_root.glob(args.scene_glob) if p.is_dir()])
    if not scene_dirs:
        raise RuntimeError(f"No scene directories found in {args.scenes_root} with {args.scene_glob}")

    records: list[dict] = []
    skipped_small = 0
    skipped_empty = 0

    for scene in scene_dirs:
        image_path = scene / args.image_rel
        if not image_path.exists():
            continue

        img = Image.open(image_path).convert("RGB")
        w, h = img.size
        mask_img = load_scene_mask(
            scene,
            target_type=args.target_type,
            fragile_rel=args.fragile_rel,
            hbin_rel=args.hbin_rel,
            void_quantile=args.void_quantile,
            target_h=h,
            target_w=w,
        )

        pix = int(mask_img.sum())
        if pix == 0:
            skipped_empty += 1
            continue
        if pix < args.min_mask_pixels:
            skipped_small += 1
            continue

        encoded = codec.encode_full_mask_to_suffix(mask_img)
        rec = {
            "image": str(image_path),
            "prefix": args.prompt,
            "suffix": encoded.suffix,
            "bbox_xyxy": list(map(int, encoded.bbox_xyxy)),
            "loc_tokens": encoded.loc_tokens,
            "seg_tokens": encoded.seg_tokens,
            "mask_pixels": pix,
            "scene_id": scene.name,
            "target_type": args.target_type,
        }
        records.append(rec)

    if not records:
        raise RuntimeError("No records generated. Increase scenes or lower --min-mask-pixels.")

    random.shuffle(records)
    n_val = int(round(len(records) * args.val_ratio))
    n_val = max(1, n_val) if len(records) > 1 else 0
    val_recs = records[:n_val]
    train_recs = records[n_val:]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_path = args.output_dir / args.all_file
    train_path = args.output_dir / args.train_file
    val_path = args.output_dir / args.val_file

    def write_jsonl(path: Path, items: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    write_jsonl(all_path, records)
    write_jsonl(train_path, train_recs)
    write_jsonl(val_path, val_recs)

    summary = {
        "num_total": len(records),
        "num_train": len(train_recs),
        "num_val": len(val_recs),
        "skipped_empty": skipped_empty,
        "skipped_small": skipped_small,
        "target_type": args.target_type,
        "prompt": args.prompt,
        "scene_glob": args.scene_glob,
        "scenes_root": str(args.scenes_root),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"wrote: {all_path}")
    print(f"wrote: {train_path}")
    print(f"wrote: {val_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
