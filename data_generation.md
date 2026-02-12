# MuJoCo Data Generation for Hybrid VLM-Geometric Pipeline

This generates synthetic inputs required to test the paper-style pipeline:

- `rgb_topdown_vlm.png` for PaliGemma prompt verification
- `H_bin.npy` (bin heightmap)
- `H_obj.npy` (incoming object heightmap)
- `fragile_mask.npy` (semantic exclusion prior)
- `M_sem.npy` (binary semantic mask from PaliGemma segmentation output)
- `pipeline_inputs.npz` bundle for quick loading

## 1) Run generation

```bash
python scripts/generate_mujoco_pipeline_inputs.py \
  --output-dir generated/mujoco_scene_001 \
  --seed 11 \
  --resolution 0.004 \
  --obj-resolution 0.003 \
  --settle-steps 1200
```

If your remote machine supports offscreen rendering (EGL/OSMesa), add:

```bash
python scripts/generate_mujoco_pipeline_inputs.py \
  --output-dir generated/mujoco_scene_001 \
  --seed 11 \
  --try-render
```

## 2) Output structure

```text
generated/mujoco_scene_001/
  metadata.json
  prompt.txt
  pipeline_inputs.npz
  scene_bin.xml
  scene_object.xml
  bin/
    rgb_topdown.png
    rgb_topdown_vlm.png
    depth_topdown.npy
    depth_topdown.png
    H_bin.npy
    H_bin.png
    fragile_mask.npy
    fragile_mask.png
    geom_ids.npy
  object/
    rgb_topdown.png
    depth_topdown.npy
    depth_topdown.png
    H_obj.npy
    H_obj.png
    geom_ids.npy
```

## 3) Generate exact report-style `M_sem` with PaliGemma

Install extra deps once:

```bash
python -m pip install jax flax
```

Run:

```bash
python scripts/run_paligemma_msem.py \
  --image generated/mujoco_scene_001/bin/rgb_topdown_vlm.png \
  --model-id google/paligemma2-3b-mix-448 \
  --task-prefix "segment " \
  --prompt "deep stable valley suitable for a heavy metallic object, avoiding the soft yellow items" \
  --output-dir generated/mujoco_scene_001/paligemma_msem \
  --auto-download-vae
```

Outputs:
- `generated/mujoco_scene_001/paligemma_msem/M_sem.npy`
- `generated/mujoco_scene_001/paligemma_msem/M_sem.png`
- `generated/mujoco_scene_001/paligemma_msem/M_sem_overlay.png`
- `generated/mujoco_scene_001/paligemma_msem/parsed_predictions.json`

## 4) Optional text-only verifier

```bash
python scripts/run_paligemma_verify.py \
  --image generated/mujoco_scene_001/bin/rgb_topdown_vlm.png \
  --prompt "Segment the deep, stable valley suitable for a heavy metallic object, avoiding the soft yellow items." \
  --output-jsonl generated/mujoco_scene_001/paligemma_verify.jsonl \
  --expected-keyword stable \
  --expected-keyword yellow
```

## 5) Quick sanity check in Python

```python
import numpy as np

data = np.load("generated/mujoco_scene_001/pipeline_inputs.npz")
print(data["H_bin"].shape, data["H_obj"].shape, data["M_fragile"].shape)
print(float(data["H_bin"].max()), float(data["H_obj"].max()))
```

## 6) Fine-tuning runbook

For rigorous PaliGemma fine-tuning workflow (dataset build + LoRA + eval), see:

- `finetune_paligemma.md`
