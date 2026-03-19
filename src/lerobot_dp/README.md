# `src/lerobot_dp`

This is the runtime package for the standalone diffusion-policy path.

## Core layers

- `cli/`: user-facing train, eval, and real-eval entrypoints
- `configs/`: draccus-parsed pipeline and policy configs
- `policies/`: diffusion config, model, checkpoint loading, processor wiring
- `processor/`: rename, normalize, device, batch, and env-specific observation processing
- `envs/`: `pusht`, `metaworld`, and `libero` adapters plus validation helpers
- `datasets/`: the current compatibility bridge to `lerobot.datasets.*`
- `robots/`: stable real-eval adapter API plus the mock adapter
- `utils/`: checkpoint, WandB, runtime helper, logging, and misc support code

## Diffusion-only hotspots

- `cli/train.py`: training loop, checkpoint cadence, train-time eval, WandB hooks
- `cli/eval.py`: rollout path and multi-task eval aggregation
- `policies/diffusion/`: the only policy family intentionally supported in `lerobot_dp`
- `envs/validation.py`: early env-vs-policy feature checks; useful when LIBERO keys or image sizes drift

## Compatibility bridge

- `datasets/factory.py`, `datasets/lerobot_dataset.py`, and `datasets/sampler.py` still depend on `lerobot.datasets.*`
- that bridge is deliberate for v1 so existing LeRobot datasets keep working unchanged
- if you want to remove the root-package dependency later, start here rather than inside `cli/`

## Directories to keep small

- `policies/`: avoid re-expanding this into a multi-policy registry unless you really want the original LeRobot complexity back
- `envs/`: avoid reintroducing Hub remote-code env loading into `lerobot_dp`
- `utils/`: prefer small runtime helpers over another global factory layer

## Useful checks after edits

```bash
python -m compileall lerobot_dp/src/lerobot_dp lerobot_dp/tests
PYTHONPATH=lerobot_dp/src pytest lerobot_dp/tests -q
```
