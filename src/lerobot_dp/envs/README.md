# `src/lerobot_dp/envs`

This directory contains the simulation adapters that `lerobot_dp` still supports.

## Supported env families

- `pusht`
- `metaworld`
- `libero`

Everything here is diffusion-eval focused. `lerobot_dp` does not intentionally keep the original LeRobot Hub env loading path.

## Files that matter most

- `configs.py`: env config dataclasses and feature declarations
- `factory.py`: suite selection and vector-env construction
- `libero.py`: LIBERO suite/task expansion, task-id filtering, and env implementation
- `utils.py`: observation conversion plus feature derivation used by policy wiring
- `validation.py`: startup-time check that env observations match the policy input contract

## LIBERO specifics

- `task_ids` are passed end-to-end so you can smoke-test only a few tasks
- the env emits wrist camera frames as `observation.images.image2` before any rename step
- the LIBERO processor flips images and flattens nested `robot_state` into an 8-D `observation.state`
- `lerobot_dp` defaults LIBERO to `256x256` to match the existing datasets and checkpoints already used in this repo

## Common pitfalls

- checkpoint expects `wrist_image`, env emits `image2`
  use `--rename_map='{"observation.images.image2":"observation.images.wrist_image"}'`
- training dataset uses `wrist_image`, but you want the new policy to align with env output directly
  use `--rename_map='{"observation.images.wrist_image":"observation.images.image2"}'`
- image shape mismatch at startup
  set `--env.observation_height=256 --env.observation_width=256` for the existing LIBERO assets in this repo

## Verification after env edits

- config or feature-map change: `PYTHONPATH=lerobot_dp/src pytest lerobot_dp/tests -q`
- runtime LIBERO change: rerun one of the LIBERO smoke eval commands from [process.md](../../../process.md)
