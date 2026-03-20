# eval

## Purpose
- This directory contains the task-specific evaluation entrypoints for CUT3R.
- Each subdirectory owns one evaluation task plus its task-specific metadata and helper utilities.
- The root docs in `docs/eval.md` tell you which shell entrypoints to run and where outputs are written.

## Start Here
- `docs/eval.md`: command-level overview and expected output locations.
- `monodepth/run.sh` and `monodepth/launch.py`: single-image depth evaluation.
- `video_depth/run.sh` and `video_depth/launch.py`: sequence depth export / evaluation on video datasets.
- `relpose/run.sh` and `relpose/launch.py`: camera trajectory / relative pose evaluation.
- `mv_recon/run.sh` and `mv_recon/launch.py`: multi-view reconstruction evaluation.

## Key Files
- `monodepth/launch.py`: builds one-view inputs and runs the model for depth maps.
- `monodepth/eval_metrics.py`: metric computation for monocular depth benchmarks.
- `video_depth/launch.py`: distributed sequence processing for video-depth style evaluation.
- `relpose/launch.py`: the main place to inspect revisit, frozen-state, and pose-solving evaluation behavior.
- `mv_recon/launch.py`: multi-view reconstruction evaluation on 7Scenes and Neural RGB-D.

## Subdirectories
- `monodepth/`: NYU / KITTI / Bonn / related single-image depth evaluation logic.
- `video_depth/`: Sintel / TUM-style sequence processing and exported depth maps.
- `relpose/`: pose trajectory metrics, pose file export, and visualization.
- `mv_recon/`: point-cloud reconstruction metrics and dataset wrappers for 7Scenes / Neural RGB-D.

## Common Edit Tasks
- If you want to add a new benchmark split, start with the task's `metadata.py`.
- If you want to change inference-time behavior such as image size, revisit count, or state freezing, edit the task's `launch.py` and then the matching `run.sh`.
- If you want to change how results are scored, edit task-local `utils.py`, `tools.py`, `criterion.py`, or `eval_metrics.py` rather than patching the model code first.
- If you want to reproduce the paper numbers, start from `run.sh` and `docs/eval.md` before touching Python files.

## Gotchas
- These scripts assume the evaluation datasets live under the `data/` layout described in the root README and `docs/eval.md`.
- Most launch scripts manipulate `sys.path` and depend on `add_ckpt_path.py`, so running them from the wrong working directory can break relative imports or file paths.
- `relpose/` and `video_depth/` use `accelerate.PartialState` for multi-process evaluation; if you change process counts, update the corresponding shell scripts as well.
- Output formats differ across tasks. Do not expect a shared `metric.json` layout for every evaluation family.
