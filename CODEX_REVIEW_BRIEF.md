# Codex Review Brief: PaliGemma Segmentation Pipeline

## Problem Statement
We are building a hybrid bin-packing pipeline where:
- A vision model proposes semantic search regions.
- A geometric/shadow-matching kernel is the final decider.

Current focus is verifying and improving PaliGemma-based segmentation output so it can produce reliable `M_sem` masks from top-down bin images.

## Intended Target Behavior
Fine-tuned model should output structured tokens that can be decoded into:
- `search_regions` (mask/polygon; currently represented as `<loc><seg>` tokenized mask)
- optional `yaw_hint_deg` (future extension)
- optional `strategy` tag (future extension)

Then the geometry kernel should make the final placement decision.

## What Was Implemented
### 1) Synthetic scene/data generation
- `scripts/generate_mujoco_pipeline_inputs.py`
  - Creates MuJoCo scenes.
  - Produces:
    - `bin/rgb_topdown_vlm.png`
    - `bin/H_bin.npy`
    - `object/H_obj.npy`
    - `bin/fragile_mask.npy`
    - `pipeline_inputs.npz`
    - `metadata.json`
- `scripts/generate_mujoco_dataset.py`
  - Batch wrapper to generate many scenes.

### 2) PaliGemma inference utilities
- `scripts/run_paligemma_verify.py`
  - Quick text-output verification for a prompt.
  - Logs `output_text` and `output_text_raw`.
- `scripts/run_paligemma_msem.py`
  - Runs PaliGemma segmentation prompt.
  - Parses `<loc####>` + `<seg###>` tokens.
  - Decodes seg tokens via VQ-VAE (`vae-oid.npz`).
  - Writes `M_sem.npy`, `M_sem.png`, overlay, and parsed JSON.

### 3) Fine-tuning/eval stack
- `scripts/paligemma_seg_codec.py`
  - Mask encode/decode helpers for PaliGemma seg tokens.
- `scripts/build_paligemma_seg_dataset.py`
  - Builds JSONL dataset with `prefix` and `suffix` (`<loc x4><seg x16>`).
  - Supports:
    - `fragile` target (yellow object mask)
    - `void` target (weak label from low-height quantile + fragile exclusion)
- `scripts/train_paligemma_seg_lora.py`
  - LoRA fine-tuning entrypoint.
- `scripts/eval_paligemma_seg_model.py`
  - Computes:
    - `valid_format_rate`
    - `loc_mae_tokens`
    - `seg_token_acc`
    - `mean_iou`

### 4) Docs
- `data_generation.md`
- `finetune_paligemma.md`

## Observed Outputs So Far
### Segmentation behavior
- Free-text run (`paligemma2-3b-pt-448`) produced nonsensical output:
  - `generated/mujoco_scene_001/paligemma_msem/paligemma_raw_output.txt`
- Segmentation run (`paligemma2-3b-mix-448` + `segment ...`) produced valid token format:
  - `generated/mujoco_scene_001/paligemma_msem_yellow/paligemma_raw_output.txt`

### Fine-tuning eval (copied outputs)
- `outputs/paligemma2_fragile_lora_debug/eval.json`
  - `valid_format_rate: 1.0`
  - `loc_mae_tokens: 1.8625`
  - `seg_token_acc: 0.671875`
  - `mean_iou: 0.7396`
- `outputs/paligemma2_fragile_lora_full/eval.json`
  - `valid_format_rate: 1.0`
  - `loc_mae_tokens: 2.5`
  - `seg_token_acc: 0.6125`
  - `mean_iou: 0.6690`

Observation: full run regressed vs debug run.

## Known Problems / Risks (Priority)
1. Training compatibility bug across Transformers versions:
   - `TrainingArguments(..., evaluation_strategy=...)` fails on some environments expecting `eval_strategy`.
   - Seen error: `unexpected keyword argument 'evaluation_strategy'`.
2. Model/task mismatch risk:
   - PT checkpoint with generic prompt gives poor outputs.
   - Structured segmentation requires segmentation-capable behavior and strict prompt format.
3. Repeated processor warning:
   - Missing explicit `<image>` token in text; processor auto-infers now, but this should be made explicit for stability.
4. Weak-label target quality risk for `void`:
   - Current `void` labels are quantile-based heuristics, not geometric-ground-truth affordance masks.
5. No automated tests yet:
   - No unit tests for token parsing, bbox conversions, mask codec roundtrip, or dataset integrity.

## What Codex Review Should Focus On
1. Correctness of `<loc>/<seg>` parsing/encoding/decoding across:
   - `scripts/run_paligemma_msem.py`
   - `scripts/paligemma_seg_codec.py`
2. Dataset target validity:
   - `fragile` labels quality
   - `void` weak-label quality and leakage risks
3. Training robustness:
   - Transformers version compatibility (`eval_strategy` vs `evaluation_strategy`)
   - checkpoint selection strategy
   - hyperparameter choices causing regression in full run
4. Evaluation rigor:
   - Are metrics sufficient for deployment?
   - Add qualitative sample dumps and error bucketing.
5. Integration alignment:
   - Ensure geometric/shadow-matching remains final decision stage.
   - VLM output should be treated as proposal prior, not final placement.

## Expected Code Review Deliverables
1. Prioritized list of critical fixes (blocking vs non-blocking).
2. Concrete patches for top 3 reliability issues.
3. Minimal test plan for:
   - parser/codec correctness
   - dataset correctness
   - train/eval reproducibility
4. Recommendation on whether to proceed with full-scale fine-tuning now or fix pipeline first.

## Reproduce Key Checks
```bash
python scripts/run_paligemma_msem.py \
  --image generated/mujoco_scene_001/bin/rgb_topdown_vlm.png \
  --model-id google/paligemma2-3b-mix-448 \
  --task-prefix "segment " \
  --prompt "yellow objects" \
  --output-dir generated/mujoco_scene_001/paligemma_msem_yellow \
  --auto-download-vae

python scripts/eval_paligemma_seg_model.py \
  --val-jsonl data/paligemma_seg_fragile/val.jsonl \
  --base-model-id google/paligemma2-3b-pt-448 \
  --adapter-path outputs/paligemma2_fragile_lora_debug/best_adapter \
  --vae-path vae-oid.npz \
  --output-json outputs/paligemma2_fragile_lora_debug/eval.json
```

## Repo Status Note
This folder currently has no `.git` directory, so pushing to GitHub must be done after git initialization or from the actual git project root.
