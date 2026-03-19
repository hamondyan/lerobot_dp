# `src/lerobot_dp/cli`

This directory is the assembly layer. The scripts are intentionally thin and should stay that way.

## Entry points

- `train.py`: offline dataset train loop, optional train-time eval, checkpoint save/resume, WandB integration
- `eval.py`: simulation rollout entrypoint for `pusht`, `metaworld`, and `libero`
- `eval_real.py`: robot-adapter driven control loop for mock or future real hardware

## Wiring flow

`train.py`

- parse `TrainPipelineConfig`
- build dataset
- build policy from dataset metadata
- build processors
- optionally build eval envs and env processors
- run updates, save checkpoints, run eval, log to WandB

`eval.py`

- parse `EvalPipelineConfig`
- build envs from `env.type`
- load policy from `policy.path`
- build env processors and policy processors
- validate env features against policy inputs before rollout
- run rollout aggregation and save videos plus `eval_info.json`

`eval_real.py`

- parse `RealEvalConfig`
- load policy from `policy.path`
- instantiate a `RobotAdapter`
- run `observation -> preprocessor -> policy -> postprocessor -> adapter.send_action`

## Edit guidance

- if you need a new CLI flag, prefer adding it to the config dataclass first
- shared processor override logic lives in `utils/runtime_utils.py`; update that instead of duplicating code across entrypoints
- if LIBERO eval fails with feature mismatches, inspect `envs/validation.py` before touching rollout logic

## Suggested verification

- training change: `PYTHONPATH=lerobot_dp/src pytest lerobot_dp/tests -q`
- eval change: rerun the relevant command from [process.md](../../../process.md)
