# cloud_opt

## Purpose
- This directory implements the global alignment / optimization stack used after pairwise CUT3R predictions are produced.
- It is mainly exercised by `demo_ga.py`, which runs feed-forward inference first and then refines a globally consistent scene.
- This is separate from the default feed-forward demo and from the training loop in `src/train.py`.

## Start Here
- `dust3r_opt/__init__.py`: `global_aligner(...)` wrapper plus the optimizer mode enum.
- `dust3r_opt/optimizer.py`: `PointCloudOptimizer`, the main optimizer that refines depth, poses, focal length, and principal point.
- `init_all.py`: minimum-spanning-tree initialization and bootstrap logic before iterative optimization.
- `base_opt.py`: shared graph-optimization machinery used by the optimizer classes.

## Key Files
- `dust3r_opt/__init__.py`: the cleanest way to see what the rest of the code is expected to expose.
- `dust3r_opt/optimizer.py`: where per-image depth maps, poses, and intrinsics become learnable optimization variables.
- `init_all.py`: strongest file to read if you want to understand how CUT3R pairwise predictions are turned into an initial global scene.
- `base_opt.py`: common graph bookkeeping, pairwise edge handling, and optimization loop scaffolding.
- `utils.py` and `commons.py`: shared math, alignment, and helper routines used by the optimizer stack.

## Subdirectories
- `dust3r_opt/`: the main optimizer package; read this before the root-level helper modules.

## Common Edit Tasks
- If you want to change the post-inference global alignment strategy, start with `dust3r_opt/optimizer.py` and `init_all.py`.
- If you want to change how scenes are initialized from pairwise edges, trace through `init_all.py` and the helper functions it calls.
- If you want to expose a new optimization mode to `demo_ga.py`, add it in `dust3r_opt/__init__.py` and then update the caller.
- If you want to debug inconsistent scale or pose behavior after optimization, inspect the pose / focal setters in `dust3r_opt/optimizer.py` and the normalization logic in `base_opt.py`.

## Gotchas
- This directory is not the main training path. Many CUT3R changes do not need any edits here unless they affect downstream global alignment.
- The optimizer expects graph-organized pairwise predictions with consistent keys and image indices. Changes to prediction field names upstream can break optimization in subtle ways.
- Initialization matters a lot. `demo_ga.py` relies on MST-style initialization before optimization, so poor initialization changes can look like optimizer failures later.
- There is code duplication between root-level helpers and `cloud_opt/dust3r_opt/`. Read call sites carefully before refactoring across both layers.
