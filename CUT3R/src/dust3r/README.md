# src/dust3r

## Purpose
- This is the main CUT3R runtime package: model definition, inference helpers, losses, dataset registry, prediction heads, and geometry/camera utilities.
- `demo.py`, `demo_ga.py`, `src/train.py`, and the evaluation scripts all pass through this package.
- This directory owns CUT3R-specific logic. The lower-level CroCo backbone lives under `src/croco/`.

## Start Here
- `model.py`: top-level `ARCroco3DStereo` model, checkpoint loading, persistent state, and decoder/head wiring.
- `inference.py`: feed-forward inference, streaming state handling, and TBPTT helpers used by training and evaluation.
- `datasets/__init__.py`: dataset registry plus the shared dataloader factory.
- `losses.py`: training criteria and image / geometry supervision.

## Key Files
- `model.py`: the highest-value file if you want to change architecture, memory state, or checkpoint loading.
- `inference.py`: where batches become predictions during demos and evaluation.
- `losses.py`: defines the losses referenced as strings in the YAML configs.
- `heads/__init__.py`: selects the linear or DPT prediction head from config strings.
- `post_process.py`: converts raw predictions into usable depth / point / camera outputs.
- `utils/camera.py`: pose encoding and decoding utilities shared by training, inference, and evaluation.
- `viz.py`: scene and camera visualization helpers used by the demos and viewer tooling.

## Subdirectories
- `datasets/`: one dataset class per processed dataset, plus shared dataset base classes and transforms.
- `heads/`: decoder heads that turn decoder features into 3D, RGB, confidence, and pose outputs.
- `utils/`: geometry, camera, image loading, rendering, and import-path helpers.

## Common Edit Tasks
- If you want to change the recurrent state, decoder flow, or output fields, start with `model.py` and then check `inference.py`.
- If you want to add or modify a training loss, edit `losses.py` and then update the config string in `config/*.yaml`.
- If you want to register a new dataset, add a dataset file under `datasets/` and export it from `datasets/__init__.py`.
- If you want to change predicted heads or output modes, trace through `heads/__init__.py`, `heads/*.py`, and `model.py`.
- If you want to change pose encoding behavior, edit `utils/camera.py` and re-check evaluation scripts that decode poses.

## Gotchas
- Many configs instantiate models, losses, and datasets via Python `eval(...)` on strings. Renaming classes or constructor args can silently break training configs and checkpoint loading.
- `src/croco/` is effectively the upstream backbone dependency. Treat CUT3R-specific edits here first, then touch CroCo only if you really need a backbone change.
- Checkpoint loading depends on args serialized inside the checkpoint. Changes to constructor signatures or class names can break `load_model(...)` and `from_pretrained(...)`.
- Long-context behavior is not controlled only here: the YAML configs and some evaluation scripts also decide `num_views`, `fixed_length`, revisit behavior, and whether state is frozen.
