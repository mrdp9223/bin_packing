#!/usr/bin/env python3
"""Generate report-style semantic mask M_sem from PaliGemma segmentation output.

Expected model output format (from official PaliGemma segmentation tooling):
  <locYYYY><locXXXX><locYYYY><locXXXX> <seg000>...<seg127> ...

This script:
1) Runs PaliGemma generation on an input image + prompt.
2) Parses <loc>/<seg> tokens from raw decoded output.
3) Reconstructs instance mask(s) from 16 seg codebook tokens each.
4) Writes binary semantic mask M_sem in {0,1}^{H x W}.
"""

from __future__ import annotations

import argparse
import functools
import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, PaliGemmaForConditionalGeneration

DEFAULT_MODEL_ID = "google/paligemma2-3b-mix-448"
DEFAULT_PROMPT = (
    "deep stable valley suitable for a heavy metallic object, "
    "avoiding the soft yellow items"
)
DEFAULT_TASK_PREFIX = "segment "
DEFAULT_VAE_URLS = [
    "https://huggingface.co/spaces/big-vision/paligemma/resolve/main/vae-oid.npz",
    "https://storage.googleapis.com/big_vision/paligemma/vae-oid.npz",
]

SEGMENT_DETECT_RE = re.compile(
    r"(.*?)"
    + r"<loc(\d{4})>\s*" * 4
    + r"(?:%s)?" % (r"<seg(\d{3})>\s*" * 16)
    + r"([^;<>]+)? ?(?:; )?",
    flags=re.DOTALL,
)


@dataclass
class ParsedObject:
    x1: int
    y1: int
    x2: int
    y2: int
    label: str
    loc_tokens: list[int]
    seg_tokens: list[int] | None
    mask_prob: np.ndarray | None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run PaliGemma and produce binary M_sem mask.")
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--task-prefix", default=DEFAULT_TASK_PREFIX)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    p.add_argument("--device", default="auto")
    p.add_argument("--hf-token", default="")
    p.add_argument(
        "--vae-path",
        type=Path,
        default=Path("vae-oid.npz"),
        help="Path to segmentation VQ-VAE weights.",
    )
    p.add_argument(
        "--auto-download-vae",
        action="store_true",
        help="Attempt to download VAE weights if missing.",
    )
    p.add_argument("--mask-threshold", type=float, default=0.5)
    p.add_argument(
        "--allow-bbox-fallback",
        action="store_true",
        help="If no <seg> tokens exist, fallback to bbox-only mask from <loc> tokens.",
    )
    return p.parse_args()


def choose_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def choose_dtype(dtype_arg: str, device: str) -> torch.dtype:
    if dtype_arg == "float16":
        return torch.float16
    if dtype_arg == "bfloat16":
        return torch.bfloat16
    if dtype_arg == "float32":
        return torch.float32
    if device.startswith("cuda"):
        return torch.bfloat16
    if device == "mps":
        return torch.float16
    return torch.float32


def build_prompt(task_prefix: str, prompt: str) -> str:
    if not task_prefix:
        return prompt
    return f"{task_prefix}{prompt}" if task_prefix.endswith(" ") else f"{task_prefix} {prompt}"


def maybe_download_vae(vae_path: Path) -> Path:
    vae_path.parent.mkdir(parents=True, exist_ok=True)
    for url in DEFAULT_VAE_URLS:
        try:
            print(f"Trying VAE download: {url}")
            with urllib.request.urlopen(url, timeout=90) as resp:
                data = resp.read()
            if not data:
                continue
            vae_path.write_bytes(data)
            print(f"Downloaded VAE to: {vae_path}")
            return vae_path
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] Failed: {url} ({type(exc).__name__}: {exc})")
    raise RuntimeError(
        "Could not download VAE weights. Provide --vae-path manually.\n"
        "Expected file: vae-oid.npz (used to decode <seg###> tokens)."
    )


def _get_params(checkpoint: dict[str, np.ndarray]) -> dict[str, dict]:
    """Convert checkpoint arrays to Flax-style param tree for mask decoder."""

    def transp(kernel: np.ndarray) -> np.ndarray:
        return np.transpose(kernel, (2, 3, 1, 0))

    def conv(name: str) -> dict[str, np.ndarray]:
        return {
            "bias": checkpoint[name + ".bias"],
            "kernel": transp(checkpoint[name + ".weight"]),
        }

    def resblock(name: str) -> dict[str, dict]:
        return {
            "Conv_0": conv(name + ".0"),
            "Conv_1": conv(name + ".2"),
            "Conv_2": conv(name + ".4"),
        }

    return {
        "_embeddings": checkpoint["_vq_vae._embedding"],
        "Conv_0": conv("decoder.0"),
        "ResBlock_0": resblock("decoder.2.net"),
        "ResBlock_1": resblock("decoder.3.net"),
        "ConvTranspose_0": conv("decoder.4"),
        "ConvTranspose_1": conv("decoder.6"),
        "ConvTranspose_2": conv("decoder.8"),
        "ConvTranspose_3": conv("decoder.10"),
        "Conv_1": conv("decoder.12"),
    }


def _quantized_values_from_codebook_indices(codebook_indices, embeddings):
    import jax.numpy as jnp

    batch_size, num_tokens = codebook_indices.shape
    if num_tokens != 16:
        raise ValueError(f"Expected 16 seg tokens, got {num_tokens}")

    enc = jnp.take(embeddings, codebook_indices.reshape((-1)), axis=0)
    enc = enc.reshape((batch_size, 4, 4, embeddings.shape[1]))
    return enc


@functools.cache
def get_reconstruct_masks(vae_path_str: str):
    """Returns function: [B,16] seg indices -> [B,64,64,1] float masks in [-1,1]."""
    import flax.linen as nn
    import jax
    import numpy as np

    class ResBlock(nn.Module):
        features: int

        @nn.compact
        def __call__(self, x):
            residual = x
            x = nn.Conv(features=self.features, kernel_size=(3, 3), padding=1)(x)
            x = nn.relu(x)
            x = nn.Conv(features=self.features, kernel_size=(3, 3), padding=1)(x)
            x = nn.relu(x)
            x = nn.Conv(features=self.features, kernel_size=(1, 1), padding=0)(x)
            return x + residual

    class Decoder(nn.Module):
        @nn.compact
        def __call__(self, x):
            dim = 128
            x = nn.Conv(features=dim, kernel_size=(1, 1), padding=0)(x)
            x = nn.relu(x)
            x = ResBlock(features=dim)(x)
            x = ResBlock(features=dim)(x)
            for _ in range(4):
                x = nn.ConvTranspose(
                    features=dim,
                    kernel_size=(4, 4),
                    strides=(2, 2),
                    padding=2,
                    transpose_kernel=True,
                )(x)
                x = nn.relu(x)
                dim //= 2
            x = nn.Conv(features=1, kernel_size=(1, 1), padding=0)(x)
            return x

    checkpoint = dict(np.load(vae_path_str))
    params = _get_params(checkpoint)

    def reconstruct(codebook_indices):
        q = _quantized_values_from_codebook_indices(codebook_indices, params["_embeddings"])
        return Decoder().apply({"params": params}, q)

    return jax.jit(reconstruct, backend="cpu")


def parse_seg_output(raw_text: str, width: int, height: int, reconstruct_masks_fn) -> list[ParsedObject]:
    objs: list[ParsedObject] = []
    text = raw_text
    while text:
        m = SEGMENT_DETECT_RE.match(text)
        if not m:
            break
        gs = list(m.groups())
        _before = gs.pop(0)
        label = (gs.pop() or "").strip()
        loc_tokens = [int(x) for x in gs[:4]]
        seg_raw = gs[4:20]

        # Official parser uses /1024 and then rounds to pixel coords.
        y1f, x1f, y2f, x2f = [t / 1024.0 for t in loc_tokens]
        y1, x1, y2, x2 = map(round, (y1f * height, x1f * width, y2f * height, x2f * width))
        y1 = int(np.clip(y1, 0, height))
        y2 = int(np.clip(y2, 0, height))
        x1 = int(np.clip(x1, 0, width))
        x2 = int(np.clip(x2, 0, width))

        mask_prob: np.ndarray | None = None
        seg_tokens: list[int] | None = None
        if seg_raw[0] is not None:
            seg_tokens = [int(x) for x in seg_raw]
            seg_arr = np.array(seg_tokens, dtype=np.int32)[None]
            m64 = np.array(reconstruct_masks_fn(seg_arr)[0, :, :, 0], dtype=np.float32)
            m64 = np.clip(m64 * 0.5 + 0.5, 0.0, 1.0)
            mask_prob = np.zeros((height, width), dtype=np.float32)
            if y2 > y1 and x2 > x1:
                crop = Image.fromarray((m64 * 255).astype(np.uint8), mode="L")
                crop = crop.resize((x2 - x1, y2 - y1), resample=Image.Resampling.BILINEAR)
                mask_prob[y1:y2, x1:x2] = np.array(crop, dtype=np.float32) / 255.0

        objs.append(
            ParsedObject(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                label=label,
                loc_tokens=loc_tokens,
                seg_tokens=seg_tokens,
                mask_prob=mask_prob,
            )
        )

        text = text[len(m.group()) :]
    return objs


def token_diagnostics(raw_text: str) -> dict[str, int]:
    return {
        "num_loc_tokens": len(re.findall(r"<loc\d{4}>", raw_text)),
        "num_seg_tokens": len(re.findall(r"<seg\d{3}>", raw_text)),
    }


def build_semantic_mask(
    objects: list[ParsedObject],
    image_size: tuple[int, int],
    threshold: float,
    allow_bbox_fallback: bool,
) -> tuple[np.ndarray, str]:
    width, height = image_size
    acc = np.zeros((height, width), dtype=np.float32)
    used = 0
    has_seg = False

    for obj in objects:
        if obj.mask_prob is not None:
            has_seg = True
            acc = np.maximum(acc, obj.mask_prob)
            used += 1

    reason = "seg_tokens_union"
    if used == 0 and allow_bbox_fallback:
        for obj in objects:
            if obj.x2 > obj.x1 and obj.y2 > obj.y1:
                acc[obj.y1 : obj.y2, obj.x1 : obj.x2] = 1.0
                used += 1
        reason = "bbox_fallback"

    if used == 0:
        if has_seg:
            raise RuntimeError("Parsed seg tokens but could not build any valid mask regions.")
        raise RuntimeError(
            "No valid segment predictions found in model output. "
            "Try a segmentation-capable checkpoint or a stricter `segment ...` prompt."
        )

    binary = (acc >= threshold).astype(np.uint8)
    return binary, reason


def save_overlay(image: Image.Image, m_sem: np.ndarray, out_path: Path) -> None:
    rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    mask = m_sem.astype(bool)
    overlay = rgb.copy()
    # Highlight selected semantic region in green.
    overlay[mask, 1] = np.clip(overlay[mask, 1].astype(np.int32) + 100, 0, 255).astype(np.uint8)
    overlay[mask, 0] = (overlay[mask, 0].astype(np.float32) * 0.5).astype(np.uint8)
    overlay[mask, 2] = (overlay[mask, 2].astype(np.float32) * 0.5).astype(np.uint8)
    Image.fromarray(overlay, mode="RGB").save(out_path)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.image.exists():
        raise FileNotFoundError(f"Image not found: {args.image}")

    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    prompt = build_prompt(args.task_prefix, args.prompt)

    print(f"Model: {args.model_id}")
    print(f"Prompt: {prompt}")
    print(f"Device: {device} | DType: {dtype}")

    image = Image.open(args.image).convert("RGB")
    width, height = image.size

    hf_kwargs = {"token": args.hf_token.strip()} if args.hf_token.strip() else {}
    processor = AutoProcessor.from_pretrained(args.model_id, **hf_kwargs)
    model = PaliGemmaForConditionalGeneration.from_pretrained(args.model_id, torch_dtype=dtype, **hf_kwargs)
    model.to(device)
    model.eval()

    inputs = processor(images=image, text=prompt, return_tensors="pt")
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    input_len = int(inputs["input_ids"].shape[-1])

    gen_kwargs = {"max_new_tokens": args.max_new_tokens}
    if args.temperature > 0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = args.temperature
    else:
        gen_kwargs["do_sample"] = False

    with torch.inference_mode():
        generated = model.generate(**inputs, **gen_kwargs)

    completion_ids = generated[0][input_len:]
    output_text = processor.decode(completion_ids, skip_special_tokens=True).strip()
    output_raw = processor.decode(completion_ids, skip_special_tokens=False).strip()
    if not output_raw:
        output_raw = processor.decode(generated[0], skip_special_tokens=False).strip()

    raw_path = args.output_dir / "paligemma_raw_output.txt"
    raw_path.write_text(output_raw + "\n", encoding="utf-8")

    vae_path = args.vae_path
    if not vae_path.exists():
        if args.auto_download_vae:
            vae_path = maybe_download_vae(vae_path)
        else:
            raise FileNotFoundError(
                f"Missing VAE file: {vae_path}\n"
                "Provide --vae-path or pass --auto-download-vae."
            )

    try:
        reconstruct_masks_fn = get_reconstruct_masks(str(vae_path.resolve()))
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Failed to initialize segmentation decoder. Install dependencies: "
            "`pip install jax flax`."
        ) from exc

    objects = parse_seg_output(output_raw, width=width, height=height, reconstruct_masks_fn=reconstruct_masks_fn)
    diag = token_diagnostics(output_raw)
    try:
        m_sem, build_reason = build_semantic_mask(
            objects,
            image_size=(width, height),
            threshold=args.mask_threshold,
            allow_bbox_fallback=args.allow_bbox_fallback,
        )
    except RuntimeError as exc:
        preview = output_raw[:400].replace("\n", "\\n")
        raise RuntimeError(
            f"{exc}\n"
            f"token_diagnostics={diag}\n"
            f"raw_preview={preview}"
        ) from exc

    np.save(args.output_dir / "M_sem.npy", m_sem.astype(np.uint8))
    Image.fromarray((m_sem * 255).astype(np.uint8), mode="L").save(args.output_dir / "M_sem.png")
    save_overlay(image, m_sem, args.output_dir / "M_sem_overlay.png")

    parsed_payload = {
        "model_id": args.model_id,
        "image": str(args.image),
        "prompt": prompt,
        "output_text": output_text,
        "output_raw": output_raw,
        "num_objects": len(objects),
        "token_diagnostics": diag,
        "mask_build_reason": build_reason,
        "objects": [
            {
                "label": o.label,
                "bbox_xyxy": [o.x1, o.y1, o.x2, o.y2],
                "loc_tokens": o.loc_tokens,
                "seg_tokens": o.seg_tokens,
                "has_mask_prob": o.mask_prob is not None,
            }
            for o in objects
        ],
    }
    (args.output_dir / "parsed_predictions.json").write_text(
        json.dumps(parsed_payload, indent=2),
        encoding="utf-8",
    )

    print("Saved:")
    print(f"  - {args.output_dir / 'M_sem.npy'}")
    print(f"  - {args.output_dir / 'M_sem.png'}")
    print(f"  - {args.output_dir / 'M_sem_overlay.png'}")
    print(f"  - {args.output_dir / 'parsed_predictions.json'}")
    print(f"  - {raw_path}")
    print(f"  - token_diagnostics: {diag}")


if __name__ == "__main__":
    main()
