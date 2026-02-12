#!/usr/bin/env python3
"""Generate many MuJoCo scenes by repeatedly invoking the scene generator."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bulk-generate MuJoCo scenes for fine-tuning.")
    p.add_argument("--output-root", type=Path, default=Path("generated/train_scenes"))
    p.add_argument("--num-scenes", type=int, default=100)
    p.add_argument("--seed-start", type=int, default=1000)
    p.add_argument("--resolution", type=float, default=0.002)
    p.add_argument("--obj-resolution", type=float, default=0.0015)
    p.add_argument("--settle-steps", type=int, default=1200)
    p.add_argument("--vlm-image-size", type=int, default=448)
    p.add_argument("--try-render", action="store_true")
    p.add_argument("--render-width", type=int, default=960)
    p.add_argument("--render-height", type=int, default=720)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve().parent / "generate_mujoco_pipeline_inputs.py"

    for i in range(args.num_scenes):
        seed = args.seed_start + i
        out_dir = args.output_root / f"scene_{seed:06d}"
        cmd = [
            sys.executable,
            str(script),
            "--output-dir",
            str(out_dir),
            "--seed",
            str(seed),
            "--resolution",
            str(args.resolution),
            "--obj-resolution",
            str(args.obj_resolution),
            "--settle-steps",
            str(args.settle_steps),
            "--vlm-image-size",
            str(args.vlm_image_size),
            "--render-width",
            str(args.render_width),
            "--render-height",
            str(args.render_height),
        ]
        if args.try_render:
            cmd.append("--try-render")
        print(f"[{i+1}/{args.num_scenes}] seed={seed} -> {out_dir}")
        subprocess.run(cmd, check=True)

    print(f"Done. Generated {args.num_scenes} scenes under {args.output_root}")


if __name__ == "__main__":
    main()
