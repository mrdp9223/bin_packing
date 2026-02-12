# Rigorous PaliGemma Fine-Tuning Plan (Segmentation)

This runbook sets up reproducible fine-tuning for `M_sem` generation.

## 0) Install dependencies

```bash
python -m pip install -U pip
python -m pip install torch transformers datasets peft accelerate pillow scipy
```

## 1) Generate many synthetic scenes

```bash
python scripts/generate_mujoco_dataset.py \
  --output-root generated/train_scenes \
  --num-scenes 500 \
  --seed-start 1000 \
  --resolution 0.002 \
  --obj-resolution 0.0015 \
  --settle-steps 1200 \
  --vlm-image-size 448
```

## 2) Build segmentation training dataset

### 2A) Object segmentation (`yellow objects`)

```bash
python scripts/build_paligemma_seg_dataset.py \
  --scenes-root generated/train_scenes \
  --scene-glob 'scene_*' \
  --target-type fragile \
  --prompt 'segment yellow objects' \
  --output-dir data/paligemma_seg_fragile \
  --vae-path vae-oid.npz \
  --auto-download-vae \
  --val-ratio 0.1 \
  --min-mask-pixels 200
```

### 2B) Void-affordance weak labels (report-style direction)

```bash
python scripts/build_paligemma_seg_dataset.py \
  --scenes-root generated/train_scenes \
  --scene-glob 'scene_*' \
  --target-type void \
  --prompt 'segment deep stable valley suitable for a heavy metallic object, avoiding soft yellow items' \
  --void-quantile 0.35 \
  --output-dir data/paligemma_seg_void \
  --vae-path vae-oid.npz \
  --auto-download-vae \
  --val-ratio 0.1 \
  --min-mask-pixels 300
```

## 3) Fine-tune with LoRA

Single GPU:

```bash
python scripts/train_paligemma_seg_lora.py \
  --train-jsonl data/paligemma_seg_void/train.jsonl \
  --val-jsonl data/paligemma_seg_void/val.jsonl \
  --model-id google/paligemma2-3b-pt-448 \
  --output-dir outputs/paligemma2_void_lora \
  --epochs 6 \
  --learning-rate 1e-4 \
  --per-device-train-batch-size 2 \
  --per-device-eval-batch-size 2 \
  --gradient-accumulation-steps 8 \
  --gradient-checkpointing \
  --bf16
```

4 GPUs (A5000 x4):

```bash
torchrun --nproc_per_node=4 scripts/train_paligemma_seg_lora.py \
  --train-jsonl data/paligemma_seg_void/train.jsonl \
  --val-jsonl data/paligemma_seg_void/val.jsonl \
  --model-id google/paligemma2-3b-pt-448 \
  --output-dir outputs/paligemma2_void_lora \
  --epochs 6 \
  --learning-rate 1e-4 \
  --per-device-train-batch-size 1 \
  --per-device-eval-batch-size 1 \
  --gradient-accumulation-steps 8 \
  --gradient-checkpointing \
  --bf16
```

## 4) Evaluate rigorously

```bash
python scripts/eval_paligemma_seg_model.py \
  --val-jsonl data/paligemma_seg_void/val.jsonl \
  --model-id google/paligemma2-3b-pt-448 \
  --adapter-path outputs/paligemma2_void_lora/best_adapter \
  --base-model-id google/paligemma2-3b-pt-448 \
  --vae-path vae-oid.npz \
  --output-json outputs/paligemma2_void_lora/eval.json
```

Track these core metrics:
- `valid_format_rate`: % outputs with valid `<loc x4> + <seg x16>`.
- `mean_iou`: predicted vs ground-truth decoded mask IoU.
- `loc_mae_tokens`: location token absolute error.
- `seg_token_acc`: token-level match rate for seg codes.

## 5) Minimum ablation matrix (recommended)

Run at least:
1. Base `paligemma2-3b-pt-448` + LoRA (void labels)
2. Base `paligemma-3b-ft-refcoco-seg-448` + LoRA (void labels)
3. Prompt variants (short vs report-style)
4. `void-quantile` in `{0.25, 0.35, 0.45}`

Pick best by `mean_iou` with `valid_format_rate >= 0.95`.
