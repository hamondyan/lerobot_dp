# lerobot_dp

`lerobot_dp` is a diffusion-policy focused subproject that lives inside the main `lerobot` repo so we can migrate code incrementally without carrying the whole LeRobot runtime into later experiments.

What it covers today:

- diffusion-only train/eval/runtime
- single-card and `accelerate` multi-card training through one code path
- simulation eval for `pusht`, `metaworld`, and `libero`
- real-eval skeleton through `RobotAdapter` plus a `MockRobotAdapter`

Compatibility promises:

- existing LeRobot diffusion checkpoints can be loaded directly
- new checkpoints keep the LeRobot diffusion layout: `config.json`, `model.safetensors`, processors, `train_config.json`
- the dataset layer still reuses `lerobot.datasets.*`; this is the only intentional root-package runtime bridge left in v1

Important LIBERO note:

- `lerobot_dp` defaults LIBERO images to `256x256`, even though upstream LeRobot has mixed defaults in different layers
- this is intentional and matches the existing LIBERO datasets and checkpoints already used in this repo

Quick start:

```bash
source /remote-home/share/chenglong/conda/bin/activate /remote-home/share/chenglong/conda/envs/lerobot
pip install -e ./lerobot_dp (if you already install lerobot environment, just run 'pip install -e . --no-deps') in the lerobot_dp directory to install path and terminal commands.
```

Helpful entry points:

- [process.md](process.md): copy-paste commands for train, resume, eval, WandB, and mock real eval
- [src/lerobot_dp/README.md](src/lerobot_dp/README.md): runtime map and edit hotspots
- [src/lerobot_dp/cli/README.md](src/lerobot_dp/cli/README.md): how the CLI assembly works
- [src/lerobot_dp/envs/README.md](src/lerobot_dp/envs/README.md): env adapters and LIBERO-specific behavior
- [tests/README.md](tests/README.md): current smoke coverage and gaps
