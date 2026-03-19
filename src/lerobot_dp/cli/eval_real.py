import json
import logging
import time
from pathlib import Path

import torch

from lerobot_dp.configs import parser
from lerobot_dp.configs.policies import PreTrainedConfig
from lerobot_dp.configs.real_eval import RealEvalConfig
from lerobot_dp.policies.factory import make_pre_post_processors, make_policy
from lerobot_dp.robots import MockRobotAdapter, RobotAdapter
from lerobot_dp.utils.runtime_utils import build_runtime_processor_kwargs
from lerobot_dp.utils.utils import init_logging


def make_robot_adapter(adapter_type: str, policy_cfg: PreTrainedConfig) -> RobotAdapter:
    if adapter_type != "mock":
        raise ValueError(f"Unsupported adapter_type '{adapter_type}'. Only 'mock' is available in v1.")
    if policy_cfg.output_features is None or "action" not in policy_cfg.output_features:
        raise ValueError("The policy config must define an `action` output feature for real evaluation.")
    return MockRobotAdapter.from_policy_features(
        observation_features=policy_cfg.input_features or {},
        action_feature=policy_cfg.output_features["action"],
    )


def _to_policy_observation(observation: dict) -> dict:
    result = {}
    for key, value in observation.items():
        tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
        if key.endswith(".image"):
            if tensor.ndim == 3:
                tensor = tensor.permute(2, 0, 1).contiguous()
            tensor = tensor.to(torch.float32) / 255.0
        result[key] = tensor
    return result


@parser.wrap()
def eval_real(cfg: RealEvalConfig) -> None:
    if cfg.policy is None:
        raise ValueError("`--policy.path` is required for real eval.")

    policy = make_policy(cfg=cfg.policy, env_cfg=None, ds_meta=None)  # type: ignore[arg-type]
    adapter = make_robot_adapter(cfg.adapter_type, policy.config)
    processor_kwargs, postprocessor_kwargs = build_runtime_processor_kwargs(
        cfg.policy,
        device=policy.config.device,
        rename_map=cfg.rename_map,
    )
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg.policy,
        pretrained_path=cfg.policy.pretrained_path,
        **processor_kwargs,
        **postprocessor_kwargs,
    )

    observations = []
    adapter.reset(seed=cfg.seed)
    for step in range(cfg.steps):
        obs = _to_policy_observation(adapter.get_observation())
        action = policy.select_action(preprocessor(obs))
        action = postprocessor(action)
        adapter.send_action(action.squeeze(0))
        observations.append({"step": step, "action_shape": list(action.shape)})
        if cfg.sleep_s > 0:
            time.sleep(cfg.sleep_s)

    adapter.close()

    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(cfg.output_dir) / "real_eval_info.json", "w") as f:
        json.dump({"steps": cfg.steps, "adapter_type": cfg.adapter_type, "trace": observations}, f, indent=2)


def main() -> None:
    init_logging()
    logging.info("Starting real evaluation.")
    eval_real()


if __name__ == "__main__":
    main()
