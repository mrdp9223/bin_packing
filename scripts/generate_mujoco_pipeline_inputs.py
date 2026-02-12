#!/usr/bin/env python3
"""Generate MuJoCo scene inputs for the hybrid VLM-geometric bin-packing pipeline.

This script creates:
- A synthetic bin scene in MuJoCo with multiple objects.
- Top-down RGB, depth, and bin heightmap H_bin via MuJoCo ray casting.
- An incoming-object heightmap H_obj from a separate MuJoCo object scene.
- Fragile-item mask and metadata needed for downstream testing.

The core heightmap path uses `mj_ray`, so it works even when OpenGL offscreen
rendering is unavailable.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image

REPORT_PROMPT = (
    "Segment the deep, stable valley suitable for a heavy metallic object, "
    "avoiding the soft yellow items."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create MuJoCo bin scene + H_bin/H_obj inputs for pipeline testing."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("generated/mujoco_scene_000"),
        help="Output directory for scene artifacts.",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--resolution", type=float, default=0.002, help="Meters per pixel for bin map.")
    parser.add_argument(
        "--obj-resolution",
        type=float,
        default=0.0015,
        help="Meters per pixel for incoming object map.",
    )
    parser.add_argument("--settle-steps", type=int, default=1200)
    parser.add_argument(
        "--z-top",
        type=float,
        default=0.40,
        help="Top ray origin z in world coordinates for bin ray casting.",
    )
    parser.add_argument(
        "--obj-z-top",
        type=float,
        default=0.25,
        help="Top ray origin z in world coordinates for object ray casting.",
    )
    parser.add_argument(
        "--try-render",
        action="store_true",
        help="Optionally try MuJoCo offscreen render for perspective RGB/depth snapshots.",
    )
    parser.add_argument("--render-width", type=int, default=960)
    parser.add_argument("--render-height", type=int, default=720)
    parser.add_argument(
        "--vlm-image-size",
        type=int,
        default=448,
        help="Square output size for VLM-ready topdown image (letterboxed).",
    )
    return parser.parse_args()


def build_bin_scene_xml(seed: int) -> tuple[str, dict[str, Any]]:
    rng = random.Random(seed)

    # Bin interior footprint in meters.
    bin_half_x = 0.24
    bin_half_y = 0.18
    wall_thickness = 0.01
    wall_height = 0.16
    floor_half_thickness = 0.01
    floor_top_z = 0.0

    object_specs = [
        {
            "name": "soft_yellow_0",
            "type": "sphere",
            "size": [0.030],
            "rgba": [0.95, 0.86, 0.16, 1.0],
            "density": 220.0,
            "base_pos": [-0.11, 0.05, 0.11],
        },
        {
            "name": "soft_yellow_1",
            "type": "box",
            "size": [0.032, 0.024, 0.015],
            "rgba": [0.96, 0.84, 0.20, 1.0],
            "density": 280.0,
            "base_pos": [0.08, -0.02, 0.12],
        },
        {
            "name": "hard_blue_0",
            "type": "box",
            "size": [0.035, 0.025, 0.030],
            "rgba": [0.20, 0.45, 0.85, 1.0],
            "density": 900.0,
            "base_pos": [-0.03, -0.09, 0.14],
        },
        {
            "name": "hard_red_0",
            "type": "cylinder",
            "size": [0.022, 0.035],
            "rgba": [0.75, 0.25, 0.22, 1.0],
            "density": 780.0,
            "base_pos": [0.12, 0.07, 0.15],
        },
        {
            "name": "green_box_0",
            "type": "box",
            "size": [0.028, 0.020, 0.022],
            "rgba": [0.26, 0.70, 0.30, 1.0],
            "density": 650.0,
            "base_pos": [-0.12, -0.05, 0.13],
        },
    ]

    body_lines: list[str] = []
    placed_specs: list[dict[str, Any]] = []
    for spec in object_specs:
        jx = rng.uniform(-0.02, 0.02)
        jy = rng.uniform(-0.02, 0.02)
        yaw = rng.uniform(-math.pi, math.pi)
        w = math.cos(yaw / 2.0)
        z = math.sin(yaw / 2.0)
        qx = 0.0
        qy = 0.0
        quat = [w, qx, qy, z]

        x = spec["base_pos"][0] + jx
        y = spec["base_pos"][1] + jy
        pz = spec["base_pos"][2]
        rgba = " ".join(f"{v:.4f}" for v in spec["rgba"])
        size = " ".join(f"{v:.4f}" for v in spec["size"])
        quat_s = " ".join(f"{v:.6f}" for v in quat)

        body_lines.append(
            f'    <body name="{spec["name"]}" pos="{x:.4f} {y:.4f} {pz:.4f}" quat="{quat_s}">\n'
            "      <freejoint/>\n"
            f'      <geom name="{spec["name"]}_geom" type="{spec["type"]}" size="{size}" '
            f'rgba="{rgba}" density="{spec["density"]:.1f}" friction="0.9 0.1 0.01"/>\n'
            "    </body>"
        )
        placed = dict(spec)
        placed["spawn_pos"] = [x, y, pz]
        placed["spawn_quat_wxyz"] = quat
        placed_specs.append(placed)

    xml = f"""
<mujoco model="hybrid_pack_scene">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="RK4"/>
  <size njmax="5000" nconmax="5000"/>
  <visual>
    <quality shadowsize="2048"/>
  </visual>
  <worldbody>
    <light name="sun" pos="0 0 2.0" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <geom name="ground" type="plane" pos="0 0 -0.02" size="2 2 0.02" rgba="0.2 0.2 0.22 1"/>

    <body name="bin_frame" pos="0 0 0">
      <geom name="bin_floor" type="box"
            pos="0 0 {-floor_half_thickness:.4f}"
            size="{bin_half_x:.4f} {bin_half_y:.4f} {floor_half_thickness:.4f}"
            rgba="0.45 0.45 0.48 1" friction="1 0.1 0.01"/>
      <geom name="bin_wall_xp" type="box"
            pos="{bin_half_x + wall_thickness:.4f} 0 {wall_height/2:.4f}"
            size="{wall_thickness:.4f} {bin_half_y + wall_thickness:.4f} {wall_height/2:.4f}"
            rgba="0.35 0.35 0.38 1"/>
      <geom name="bin_wall_xm" type="box"
            pos="{-bin_half_x - wall_thickness:.4f} 0 {wall_height/2:.4f}"
            size="{wall_thickness:.4f} {bin_half_y + wall_thickness:.4f} {wall_height/2:.4f}"
            rgba="0.35 0.35 0.38 1"/>
      <geom name="bin_wall_yp" type="box"
            pos="0 {bin_half_y + wall_thickness:.4f} {wall_height/2:.4f}"
            size="{bin_half_x:.4f} {wall_thickness:.4f} {wall_height/2:.4f}"
            rgba="0.35 0.35 0.38 1"/>
      <geom name="bin_wall_ym" type="box"
            pos="0 {-bin_half_y - wall_thickness:.4f} {wall_height/2:.4f}"
            size="{bin_half_x:.4f} {wall_thickness:.4f} {wall_height/2:.4f}"
            rgba="0.35 0.35 0.38 1"/>
    </body>

    <camera name="top" pos="0 0 0.70" xyaxes="1 0 0 0 -1 0" fovy="45"/>
    <camera name="oblique" pos="0.56 -0.52 0.42" xyaxes="0.70 0.70 0 -0.32 0.32 0.89" fovy="52"/>

{chr(10).join(body_lines)}

  </worldbody>
</mujoco>
""".strip()

    scene_meta = {
        "bin_half_x": bin_half_x,
        "bin_half_y": bin_half_y,
        "wall_thickness": wall_thickness,
        "wall_height": wall_height,
        "floor_half_thickness": floor_half_thickness,
        "floor_top_z": floor_top_z,
        "objects": placed_specs,
    }
    return xml, scene_meta


def build_incoming_object_xml(seed: int) -> tuple[str, dict[str, Any]]:
    rng = random.Random(seed + 999)
    yaw = rng.uniform(-math.pi, math.pi)
    w = math.cos(yaw / 2.0)
    z = math.sin(yaw / 2.0)

    # Box half extents (m) for incoming heavy metallic object.
    size = [0.042, 0.028, 0.020]
    xml = f"""
<mujoco model="incoming_object_scene">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 0" size="1 1 0.02" rgba="0.86 0.86 0.86 1"/>
    <body name="incoming_heavy_metal" pos="0 0 0.12" quat="{w:.6f} 0 0 {z:.6f}">
      <freejoint/>
      <geom name="incoming_heavy_metal_geom" type="box"
            size="{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}"
            rgba="0.62 0.62 0.66 1" density="2300" friction="1 0.1 0.01"/>
    </body>
    <camera name="top" pos="0 0 0.45" xyaxes="1 0 0 0 -1 0" fovy="38"/>
  </worldbody>
</mujoco>
""".strip()

    return xml, {"size_half_extents_m": size, "spawn_yaw_rad": yaw}


def settle_model(model: mujoco.MjModel, data: mujoco.MjData, steps: int) -> None:
    for _ in range(steps):
        mujoco.mj_step(model, data)


def create_grid(x_min: float, x_max: float, y_min: float, y_max: float, resolution: float) -> tuple[np.ndarray, np.ndarray]:
    nx = int(round((x_max - x_min) / resolution)) + 1
    ny = int(round((y_max - y_min) / resolution)) + 1
    xs = np.linspace(x_min, x_max, nx, dtype=np.float32)
    # Reverse y so row 0 corresponds to max y (image-like convention).
    ys = np.linspace(y_max, y_min, ny, dtype=np.float32)
    return xs, ys


def get_geom_names(model: mujoco.MjModel) -> list[str]:
    names: list[str] = []
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        names.append(name or f"geom_{geom_id}")
    return names


def raycast_topdown(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    xs: np.ndarray,
    ys: np.ndarray,
    z_top: float,
    floor_z: float,
    fragile_geom_ids: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h = len(ys)
    w = len(xs)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    depth = np.full((h, w), np.nan, dtype=np.float32)
    height = np.zeros((h, w), dtype=np.float32)
    geom_ids = np.full((h, w), -1, dtype=np.int32)
    fragile_mask = np.zeros((h, w), dtype=np.uint8)

    ray_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    fragile_geom_ids = fragile_geom_ids or set()

    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            origin = np.array([float(x), float(y), float(z_top)], dtype=np.float64)
            out_geom = np.array([-1], dtype=np.int32)
            dist = mujoco.mj_ray(model, data, origin, ray_dir, None, 1, -1, out_geom)
            if dist < 0:
                continue

            gid = int(out_geom[0])
            geom_ids[iy, ix] = gid
            z_hit = z_top - float(dist)
            if z_hit < floor_z:
                z_hit = floor_z

            depth[iy, ix] = float(dist)
            height[iy, ix] = float(z_hit - floor_z)

            if gid >= 0:
                rgba = np.clip(model.geom_rgba[gid, :3], 0.0, 1.0)
                rgb[iy, ix] = (rgba * 255.0).astype(np.uint8)
                if gid in fragile_geom_ids:
                    fragile_mask[iy, ix] = 1

    return rgb, depth, height, geom_ids, fragile_mask


def save_float_visual(arr: np.ndarray, out_path: Path) -> None:
    vis = np.array(arr, copy=True)
    finite = np.isfinite(vis)
    if not finite.any():
        img = np.zeros_like(vis, dtype=np.uint8)
    else:
        lo = float(np.nanmin(vis[finite]))
        hi = float(np.nanmax(vis[finite]))
        if hi <= lo + 1e-12:
            img = np.zeros_like(vis, dtype=np.uint8)
        else:
            norm = (vis - lo) / (hi - lo)
            norm[~finite] = 0.0
            img = np.clip(norm * 255.0, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(img, mode="L").save(out_path)


def save_mask_visual(mask: np.ndarray, out_path: Path) -> None:
    Image.fromarray((mask > 0).astype(np.uint8) * 255, mode="L").save(out_path)


def save_rgb(rgb: np.ndarray, out_path: Path) -> None:
    Image.fromarray(rgb, mode="RGB").save(out_path)


def save_letterboxed_rgb(rgb: np.ndarray, out_path: Path, target_size: int) -> None:
    """Save square letterboxed RGB without distorting aspect ratio."""
    src = Image.fromarray(rgb, mode="RGB")
    w, h = src.size
    scale = min(target_size / float(w), target_size / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = src.resize((new_w, new_h), Image.Resampling.BICUBIC)

    canvas = Image.new("RGB", (target_size, target_size), color=(20, 20, 20))
    x0 = (target_size - new_w) // 2
    y0 = (target_size - new_h) // 2
    canvas.paste(resized, (x0, y0))
    canvas.save(out_path)


def maybe_render_snapshots(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    output_dir: Path,
    render_w: int,
    render_h: int,
) -> dict[str, str]:
    renderer = None
    snapshot_paths: dict[str, str] = {}
    try:
        renderer = mujoco.Renderer(model, height=render_h, width=render_w)

        renderer.update_scene(data, camera="oblique")
        oblique_rgb = renderer.render()
        oblique_path = output_dir / "bin" / "rgb_oblique.png"
        save_rgb(oblique_rgb, oblique_path)
        snapshot_paths["rgb_oblique"] = str(oblique_path)

        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera="oblique")
        oblique_depth = renderer.render().astype(np.float32)
        depth_path = output_dir / "bin" / "depth_oblique.npy"
        np.save(depth_path, oblique_depth)
        snapshot_paths["depth_oblique_npy"] = str(depth_path)
        save_float_visual(oblique_depth, output_dir / "bin" / "depth_oblique.png")
        snapshot_paths["depth_oblique_png"] = str(output_dir / "bin" / "depth_oblique.png")
    except Exception as exc:
        print(f"[warn] Offscreen rendering skipped: {exc}")
    finally:
        if renderer is not None:
            renderer.close()
    return snapshot_paths


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    out_root = args.output_dir
    (out_root / "bin").mkdir(parents=True, exist_ok=True)
    (out_root / "object").mkdir(parents=True, exist_ok=True)

    bin_xml, scene_meta = build_bin_scene_xml(args.seed)
    object_xml, object_meta = build_incoming_object_xml(args.seed)

    (out_root / "scene_bin.xml").write_text(bin_xml, encoding="utf-8")
    (out_root / "scene_object.xml").write_text(object_xml, encoding="utf-8")

    # Simulate bin scene.
    model_bin = mujoco.MjModel.from_xml_string(bin_xml)
    data_bin = mujoco.MjData(model_bin)
    settle_model(model_bin, data_bin, args.settle_steps)
    mujoco.mj_forward(model_bin, data_bin)

    bin_half_x = float(scene_meta["bin_half_x"])
    bin_half_y = float(scene_meta["bin_half_y"])
    floor_z = float(scene_meta["floor_top_z"])
    x_min, x_max = -bin_half_x, bin_half_x
    y_min, y_max = -bin_half_y, bin_half_y
    xs_bin, ys_bin = create_grid(x_min, x_max, y_min, y_max, args.resolution)

    geom_names = get_geom_names(model_bin)
    fragile_geom_ids = {
        gid for gid, name in enumerate(geom_names) if name.startswith("soft_yellow")
    }
    rgb_bin, depth_bin, h_bin, geom_ids_bin, fragile_mask = raycast_topdown(
        model_bin,
        data_bin,
        xs_bin,
        ys_bin,
        args.z_top,
        floor_z=floor_z,
        fragile_geom_ids=fragile_geom_ids,
    )

    save_rgb(rgb_bin, out_root / "bin" / "rgb_topdown.png")
    vlm_rgb_rel = "bin/rgb_topdown_vlm.png"
    save_letterboxed_rgb(
        rgb_bin,
        out_root / vlm_rgb_rel,
        target_size=args.vlm_image_size,
    )
    np.save(out_root / "bin" / "depth_topdown.npy", depth_bin)
    np.save(out_root / "bin" / "H_bin.npy", h_bin)
    np.save(out_root / "bin" / "geom_ids.npy", geom_ids_bin)
    np.save(out_root / "bin" / "fragile_mask.npy", fragile_mask)
    save_float_visual(depth_bin, out_root / "bin" / "depth_topdown.png")
    save_float_visual(h_bin, out_root / "bin" / "H_bin.png")
    save_mask_visual(fragile_mask, out_root / "bin" / "fragile_mask.png")

    snapshot_paths: dict[str, str] = {}
    if args.try_render:
        snapshot_paths = maybe_render_snapshots(
            model_bin,
            data_bin,
            out_root,
            render_w=args.render_width,
            render_h=args.render_height,
        )

    # Simulate incoming object scene and generate H_obj.
    model_obj = mujoco.MjModel.from_xml_string(object_xml)
    data_obj = mujoco.MjData(model_obj)
    settle_model(model_obj, data_obj, args.settle_steps // 2)
    mujoco.mj_forward(model_obj, data_obj)

    size_half = object_meta["size_half_extents_m"]
    obj_margin = 0.05
    obj_x_min = -float(size_half[0]) - obj_margin
    obj_x_max = float(size_half[0]) + obj_margin
    obj_y_min = -float(size_half[1]) - obj_margin
    obj_y_max = float(size_half[1]) + obj_margin
    xs_obj, ys_obj = create_grid(obj_x_min, obj_x_max, obj_y_min, obj_y_max, args.obj_resolution)

    rgb_obj, depth_obj, h_obj, geom_ids_obj, _ = raycast_topdown(
        model_obj,
        data_obj,
        xs_obj,
        ys_obj,
        args.obj_z_top,
        floor_z=0.0,
        fragile_geom_ids=None,
    )

    save_rgb(rgb_obj, out_root / "object" / "rgb_topdown.png")
    np.save(out_root / "object" / "depth_topdown.npy", depth_obj)
    np.save(out_root / "object" / "H_obj.npy", h_obj)
    np.save(out_root / "object" / "geom_ids.npy", geom_ids_obj)
    save_float_visual(depth_obj, out_root / "object" / "depth_topdown.png")
    save_float_visual(h_obj, out_root / "object" / "H_obj.png")

    # Convenience bundle for downstream loading.
    np.savez_compressed(
        out_root / "pipeline_inputs.npz",
        H_bin=h_bin.astype(np.float32),
        H_obj=h_obj.astype(np.float32),
        M_fragile=fragile_mask.astype(np.uint8),
        depth_bin=depth_bin.astype(np.float32),
        depth_obj=depth_obj.astype(np.float32),
        rgb_bin=rgb_bin.astype(np.uint8),
        rgb_obj=rgb_obj.astype(np.uint8),
        x_coords_bin=xs_bin.astype(np.float32),
        y_coords_bin=ys_bin.astype(np.float32),
        x_coords_obj=xs_obj.astype(np.float32),
        y_coords_obj=ys_obj.astype(np.float32),
    )

    (out_root / "prompt.txt").write_text(REPORT_PROMPT + "\n", encoding="utf-8")

    meta = {
        "seed": args.seed,
        "prompt_report": REPORT_PROMPT,
        "bin_scene": {
            **scene_meta,
            "settle_steps": args.settle_steps,
            "grid": {
                "resolution_m_per_px": args.resolution,
                "x_min": x_min,
                "x_max": x_max,
                "y_min": y_min,
                "y_max": y_max,
                "width_px": int(len(xs_bin)),
                "height_px": int(len(ys_bin)),
                "z_top": args.z_top,
                "floor_z": floor_z,
            },
            "files": {
                "scene_xml": "scene_bin.xml",
                "rgb_topdown": "bin/rgb_topdown.png",
                "rgb_topdown_vlm": vlm_rgb_rel,
                "depth_topdown_npy": "bin/depth_topdown.npy",
                "depth_topdown_png": "bin/depth_topdown.png",
                "H_bin_npy": "bin/H_bin.npy",
                "H_bin_png": "bin/H_bin.png",
                "fragile_mask_npy": "bin/fragile_mask.npy",
                "fragile_mask_png": "bin/fragile_mask.png",
            },
            "optional_renderer_files": snapshot_paths,
        },
        "incoming_object": {
            **object_meta,
            "grid": {
                "resolution_m_per_px": args.obj_resolution,
                "x_min": obj_x_min,
                "x_max": obj_x_max,
                "y_min": obj_y_min,
                "y_max": obj_y_max,
                "width_px": int(len(xs_obj)),
                "height_px": int(len(ys_obj)),
                "z_top": args.obj_z_top,
                "floor_z": 0.0,
            },
            "files": {
                "scene_xml": "scene_object.xml",
                "rgb_topdown": "object/rgb_topdown.png",
                "depth_topdown_npy": "object/depth_topdown.npy",
                "depth_topdown_png": "object/depth_topdown.png",
                "H_obj_npy": "object/H_obj.npy",
                "H_obj_png": "object/H_obj.png",
            },
        },
        "bundle_file": "pipeline_inputs.npz",
        "notes": [
            "H_bin and H_obj are metric heightmaps in meters.",
            "fragile_mask marks pixels where top-most hit geom name starts with 'soft_yellow'.",
            "rgb_topdown_vlm.png is letterboxed (no aspect-ratio distortion) for Paligemma input experiments.",
        ],
    }
    write_json(out_root / "metadata.json", meta)

    print(f"Generated pipeline inputs in: {out_root}")
    print("Key files:")
    print(f"  - {out_root / vlm_rgb_rel}")
    print(f"  - {out_root / 'bin' / 'H_bin.npy'}")
    print(f"  - {out_root / 'object' / 'H_obj.npy'}")
    print(f"  - {out_root / 'bin' / 'fragile_mask.npy'}")
    print(f"  - {out_root / 'pipeline_inputs.npz'}")
    print(f"  - {out_root / 'metadata.json'}")


if __name__ == "__main__":
    main()
