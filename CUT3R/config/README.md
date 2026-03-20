# config

## Purpose
- This directory contains the training and fine-tuning experiment configs loaded by `src/train.py`.
- The files are plain YAML, but their values are executable in practice: model, dataset, and loss fields are Python expressions evaluated at runtime.
- These configs are the fastest way to understand the released training stages.

## Start Here
- `stage1.yaml`: first-stage 224-resolution training with a linear head and short fixed-length sequences.
- `stage2.yaml`: continues from stage 1 on a broader dataset mix while staying in the 224 + linear regime.
- `stage3.yaml`: moves to the 512-resolution DPT head while still using short fixed-length sequences.
- `stage4.yaml`: long-context training with 32 views, initialized from stage 3.
- `dpt_512_vary_4_64.yaml`: fine-tuning / released long-context 512 checkpoint with variable-length inputs.
- `linear_224_fixed_16.yaml`: fine-tuning / released 224 checkpoint with 16 fixed views.

## Key Files
- `stage1.yaml`: best starting point for understanding the base training recipe and dataset string format.
- `stage2.yaml`: shows how later stages inherit the previous checkpoint while keeping the same head family.
- `stage3.yaml`: shows the switch from linear to DPT output heads.
- `stage4.yaml`: introduces long-context training and encoder freezing.
- `dpt_512_vary_4_64.yaml`: closest match to the released 512 checkpoint used in the public demo.
- `linear_224_fixed_16.yaml`: closest match to the released 224 checkpoint.

## Subdirectories
- None. The complexity here is in the config values rather than in nested files.

## Common Edit Tasks
- If you want to change dataset paths or sampling weights, edit the `dataset*`, `train_dataset`, and `test_dataset` entries.
- If you want to change model capacity, output head, resolution, or sequence length, edit `model`, `resolution`, `num_views`, `long_context`, and `fixed_length`.
- If you want to change optimization behavior, edit `batch_size`, `accum_iter`, `lr`, `min_lr`, `epochs`, and `warmup_epochs`.
- If you want to resume a different training stage, edit `pretrained`, `resume`, and `exp_name` together so the run directory and checkpoint chain still make sense.

## Gotchas
- These files are normally used from `src/` via `accelerate launch --multi_gpu train.py --config-name ...`, so many dataset paths are written relative to `src/`, not the repository root.
- Small typos in the model / loss / dataset strings will fail only when `train.py` evaluates them, not when the YAML is parsed.
- Later stage configs are not independent recipes. `stage2.yaml`, `stage3.yaml`, and `stage4.yaml` expect checkpoints produced by earlier stages.
- `dpt_512_vary_4_64.yaml` and `linear_224_fixed_16.yaml` are better treated as fine-tuning or released-checkpoint configs than as full from-scratch recipes.
