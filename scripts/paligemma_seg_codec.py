#!/usr/bin/env python3
"""Utilities for PaliGemma segmentation token encoding/decoding.

Implements the lightweight VQ-VAE codec used by PaliGemma segmentation:
- Encode binary masks to 16 <seg###> tokens.
- Decode 16 <seg###> tokens back to a 64x64 mask template.
- Convert between bbox/mask and <loc####>/<seg###> suffix strings.

Reference architecture:
- big_vision/proj/paligemma/segmentation.py
- big_vision/evaluators/proj/paligemma/transfers/segmentation.py
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DEFAULT_VAE_URLS = [
    "https://huggingface.co/spaces/big-vision/paligemma/resolve/main/vae-oid.npz",
    "https://storage.googleapis.com/big_vision/paligemma/vae-oid.npz",
]


def maybe_download_vae(vae_path: Path, urls: list[str] | None = None) -> Path:
    vae_path.parent.mkdir(parents=True, exist_ok=True)
    urls = urls or DEFAULT_VAE_URLS
    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                data = resp.read()
            if data:
                vae_path.write_bytes(data)
                return vae_path
        except Exception:
            continue
    raise RuntimeError(f"Could not download VAE checkpoint to {vae_path}")


def format_loc_token(x: int) -> str:
    return f"<loc{x:04d}>"


def format_seg_token(x: int) -> str:
    return f"<seg{x:03d}>"


def mask_to_bbox_xyxy(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return None
    y1 = int(ys.min())
    y2 = int(ys.max()) + 1
    x1 = int(xs.min())
    x2 = int(xs.max()) + 1
    return x1, y1, x2, y2


def bbox_xyxy_to_loc_tokens(bbox_xyxy: tuple[int, int, int, int], width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = bbox_xyxy
    # PaliGemma expects order: y1, x1, y2, x2 binned to [0, 1023].
    y1n = max(0.0, min(1.0, y1 / float(height)))
    x1n = max(0.0, min(1.0, x1 / float(width)))
    y2n = max(0.0, min(1.0, y2 / float(height)))
    x2n = max(0.0, min(1.0, x2 / float(width)))
    vals = [y1n, x1n, y2n, x2n]
    return [int(np.clip(round(v * 1023.0), 0, 1023)) for v in vals]


def loc_tokens_to_bbox_xyxy(loc_tokens: list[int], width: int, height: int) -> tuple[int, int, int, int]:
    if len(loc_tokens) != 4:
        raise ValueError(f"Expected 4 loc tokens, got {len(loc_tokens)}")
    y1, x1, y2, x2 = [int(t) for t in loc_tokens]
    y1p = int(np.clip(round((y1 / 1024.0) * height), 0, height))
    x1p = int(np.clip(round((x1 / 1024.0) * width), 0, width))
    y2p = int(np.clip(round((y2 / 1024.0) * height), 0, height))
    x2p = int(np.clip(round((x2 / 1024.0) * width), 0, width))
    return x1p, y1p, x2p, y2p


def letterbox_mask_native_to_target(mask_native: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Map native mask to target image via letterbox rule used in generator."""
    src_h, src_w = mask_native.shape
    scale = min(target_w / float(src_w), target_h / float(src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2

    resized = np.array(
        Image.fromarray((mask_native > 0).astype(np.uint8) * 255, mode="L").resize(
            (new_w, new_h), resample=Image.Resampling.NEAREST
        ),
        dtype=np.uint8,
    )
    out = np.zeros((target_h, target_w), dtype=np.uint8)
    out[y0 : y0 + new_h, x0 : x0 + new_w] = (resized > 127).astype(np.uint8)
    return out


class _ResBlock(torch.nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv0 = torch.nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.conv1 = torch.nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.conv2 = torch.nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = x
        x = F.relu(self.conv0(x))
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        return x + r


class _MaskEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv0 = torch.nn.Conv2d(1, 16, kernel_size=4, stride=2, padding=1)
        self.conv2 = torch.nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1)
        self.conv4 = torch.nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)
        self.conv6 = torch.nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)
        self.res8 = _ResBlock(128)
        self.res9 = _ResBlock(128)
        self.conv10 = torch.nn.Conv2d(128, 512, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv0(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv4(x))
        x = F.relu(self.conv6(x))
        x = self.res8(x)
        x = self.res9(x)
        x = self.conv10(x)
        return x


class _MaskDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv0 = torch.nn.Conv2d(512, 128, kernel_size=1, stride=1, padding=0)
        self.res0 = _ResBlock(128)
        self.res1 = _ResBlock(128)
        self.deconv4 = torch.nn.ConvTranspose2d(128, 128, kernel_size=4, stride=2, padding=1)
        self.deconv6 = torch.nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)
        self.deconv8 = torch.nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1)
        self.deconv10 = torch.nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1)
        self.conv12 = torch.nn.Conv2d(16, 1, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv0(x))
        x = self.res0(x)
        x = self.res1(x)
        x = F.relu(self.deconv4(x))
        x = F.relu(self.deconv6(x))
        x = F.relu(self.deconv8(x))
        x = F.relu(self.deconv10(x))
        x = self.conv12(x)
        return x


@dataclass
class EncodedMask:
    loc_tokens: list[int]
    seg_tokens: list[int]
    bbox_xyxy: tuple[int, int, int, int]
    suffix: str


class PaliGemmaSegCodec:
    """Encode/decode masks with the PaliGemma segmentation VQ-VAE."""

    def __init__(self, vae_path: str | Path, device: str = "cpu"):
        self.vae_path = Path(vae_path)
        self.device = torch.device(device)
        ckpt = np.load(self.vae_path)
        self.embeddings = torch.tensor(ckpt["_vq_vae._embedding"], dtype=torch.float32, device=self.device)

        self.encoder = _MaskEncoder().to(self.device).eval()
        self.decoder = _MaskDecoder().to(self.device).eval()
        self._load_encoder_weights(ckpt)
        self._load_decoder_weights(ckpt)

        for p in self.encoder.parameters():
            p.requires_grad = False
        for p in self.decoder.parameters():
            p.requires_grad = False

    def _set_conv(self, conv: torch.nn.Module, w: np.ndarray, b: np.ndarray) -> None:
        conv.weight.data.copy_(torch.tensor(w, dtype=torch.float32, device=self.device))
        conv.bias.data.copy_(torch.tensor(b, dtype=torch.float32, device=self.device))

    def _load_resblock(self, block: _ResBlock, prefix: str, ckpt: np.lib.npyio.NpzFile) -> None:
        self._set_conv(block.conv0, ckpt[prefix + ".0.weight"], ckpt[prefix + ".0.bias"])
        self._set_conv(block.conv1, ckpt[prefix + ".2.weight"], ckpt[prefix + ".2.bias"])
        self._set_conv(block.conv2, ckpt[prefix + ".4.weight"], ckpt[prefix + ".4.bias"])

    def _load_encoder_weights(self, ckpt: np.lib.npyio.NpzFile) -> None:
        self._set_conv(self.encoder.conv0, ckpt["encoder.0.weight"], ckpt["encoder.0.bias"])
        self._set_conv(self.encoder.conv2, ckpt["encoder.2.weight"], ckpt["encoder.2.bias"])
        self._set_conv(self.encoder.conv4, ckpt["encoder.4.weight"], ckpt["encoder.4.bias"])
        self._set_conv(self.encoder.conv6, ckpt["encoder.6.weight"], ckpt["encoder.6.bias"])
        self._load_resblock(self.encoder.res8, "encoder.8.net", ckpt)
        self._load_resblock(self.encoder.res9, "encoder.9.net", ckpt)
        self._set_conv(self.encoder.conv10, ckpt["encoder.10.weight"], ckpt["encoder.10.bias"])

    def _load_decoder_weights(self, ckpt: np.lib.npyio.NpzFile) -> None:
        self._set_conv(self.decoder.conv0, ckpt["decoder.0.weight"], ckpt["decoder.0.bias"])
        self._load_resblock(self.decoder.res0, "decoder.2.net", ckpt)
        self._load_resblock(self.decoder.res1, "decoder.3.net", ckpt)
        self._set_conv(self.decoder.deconv4, ckpt["decoder.4.weight"], ckpt["decoder.4.bias"])
        self._set_conv(self.decoder.deconv6, ckpt["decoder.6.weight"], ckpt["decoder.6.bias"])
        self._set_conv(self.decoder.deconv8, ckpt["decoder.8.weight"], ckpt["decoder.8.bias"])
        self._set_conv(self.decoder.deconv10, ckpt["decoder.10.weight"], ckpt["decoder.10.bias"])
        self._set_conv(self.decoder.conv12, ckpt["decoder.12.weight"], ckpt["decoder.12.bias"])

    def encode_mask_64(self, mask_64: np.ndarray) -> list[int]:
        """Encode [64,64] mask with values in [0,1] to 16 seg tokens."""
        x = np.asarray(mask_64, dtype=np.float32)
        if x.shape != (64, 64):
            raise ValueError(f"Expected mask shape (64,64), got {x.shape}")
        x = np.clip(x, 0.0, 1.0)
        # Match big_vision normalization.
        x = 2.0 * (x - 0.5)
        t = torch.from_numpy(x[None, None]).to(self.device)
        with torch.no_grad():
            z = self.encoder(t)  # [1,512,4,4]
            z = z.permute(0, 2, 3, 1).reshape(-1, 512)  # [16,512]
            e = self.embeddings  # [128,512]
            dist = (z.pow(2).sum(dim=1, keepdim=True) + e.pow(2).sum(dim=1)[None] - 2.0 * z @ e.t())
            idx = torch.argmin(dist, dim=1).detach().cpu().numpy().astype(np.int32)
        return idx.tolist()

    def decode_seg_tokens_64(self, seg_tokens: list[int]) -> np.ndarray:
        """Decode 16 seg tokens to [64,64] float mask in [0,1]."""
        if len(seg_tokens) != 16:
            raise ValueError(f"Expected 16 seg tokens, got {len(seg_tokens)}")
        idx = torch.tensor(seg_tokens, dtype=torch.long, device=self.device)[None]
        with torch.no_grad():
            quant = self.embeddings[idx.reshape(-1)].reshape(1, 4, 4, 512)
            quant = quant.permute(0, 3, 1, 2).contiguous()  # [1,512,4,4]
            out = self.decoder(quant)  # [1,1,64,64]
            out = out[0, 0].detach().cpu().numpy().astype(np.float32)
        out = np.clip(out * 0.5 + 0.5, 0.0, 1.0)
        return out

    def encode_mask_crop(self, mask_crop: np.ndarray) -> list[int]:
        """Resize crop to 64x64 and encode."""
        mask_img = Image.fromarray((np.clip(mask_crop, 0, 1) * 255).astype(np.uint8), mode="L")
        mask_64 = np.array(mask_img.resize((64, 64), resample=Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        return self.encode_mask_64(mask_64)

    def encode_full_mask_to_suffix(self, mask: np.ndarray) -> EncodedMask:
        """Encode full-image binary mask to loc+seg suffix."""
        mask_bin = (mask > 0).astype(np.uint8)
        h, w = mask_bin.shape
        bbox = mask_to_bbox_xyxy(mask_bin)
        if bbox is None:
            raise ValueError("Mask is empty")
        x1, y1, x2, y2 = bbox
        crop = mask_bin[y1:y2, x1:x2].astype(np.float32)
        seg_tokens = self.encode_mask_crop(crop)
        loc_tokens = bbox_xyxy_to_loc_tokens(bbox, width=w, height=h)
        suffix = "".join(format_loc_token(x) for x in loc_tokens) + "".join(
            format_seg_token(x) for x in seg_tokens
        )
        return EncodedMask(loc_tokens=loc_tokens, seg_tokens=seg_tokens, bbox_xyxy=bbox, suffix=suffix)

