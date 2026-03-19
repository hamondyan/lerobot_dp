# `lerobot_dp/tests`

This test directory is intentionally small and smoke-oriented.

## What is covered now

- local diffusion checkpoint save/load
- processor roundtrip loading
- CLI override handling for pretrained configs
- mock real-eval loop
- WandB config parsing and offline resume id recovery
- LIBERO `task_ids` forwarding into env construction
- LIBERO startup validation for rename-map and image-size mismatches
- 2-process `accelerate` smoke

## What is still missing

- full end-to-end dataset-backed train smoke for each supported benchmark
- automatic LIBERO rollout smoke against the real installed simulator stack
- richer checkpoint resume coverage beyond the minimal multi-process smoke

## Typical commands

```bash
python -m compileall lerobot_dp/src/lerobot_dp lerobot_dp/tests
PYTHONPATH=lerobot_dp/src pytest lerobot_dp/tests -q
```

If you change actual simulator behavior, also rerun the copy-paste commands from [process.md](../process.md).
