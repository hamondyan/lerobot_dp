from typing import Any

import torch

from lerobot_dp.configs.policies import PreTrainedConfig
from lerobot_dp.configs.types import FeatureType
from lerobot_dp.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot_dp.datasets.utils import dataset_to_policy_features
from lerobot_dp.envs.configs import EnvConfig
from lerobot_dp.envs.utils import env_to_policy_features
from lerobot_dp.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot_dp.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot_dp.policies.pretrained import PreTrainedPolicy
from lerobot_dp.processor import PolicyAction, PolicyProcessorPipeline
from lerobot_dp.processor.converters import (
    batch_to_transition,
    policy_action_to_transition,
    transition_to_batch,
    transition_to_policy_action,
)
from lerobot_dp.utils.constants import (
    POLICY_POSTPROCESSOR_DEFAULT_NAME,
    POLICY_PREPROCESSOR_DEFAULT_NAME,
)


def get_policy_class(name: str) -> type[PreTrainedPolicy]:
    if name != "diffusion":
        raise ValueError(f"Policy type '{name}' is not available in lerobot_dp.")
    return DiffusionPolicy


def make_pre_post_processors(
    policy_cfg: PreTrainedConfig,
    pretrained_path: str | None = None,
    **kwargs,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    if pretrained_path:
        return (
            PolicyProcessorPipeline.from_pretrained(
                pretrained_model_name_or_path=pretrained_path,
                config_filename=kwargs.get(
                    "preprocessor_config_filename", f"{POLICY_PREPROCESSOR_DEFAULT_NAME}.json"
                ),
                overrides=kwargs.get("preprocessor_overrides", {}),
                to_transition=batch_to_transition,
                to_output=transition_to_batch,
            ),
            PolicyProcessorPipeline.from_pretrained(
                pretrained_model_name_or_path=pretrained_path,
                config_filename=kwargs.get(
                    "postprocessor_config_filename", f"{POLICY_POSTPROCESSOR_DEFAULT_NAME}.json"
                ),
                overrides=kwargs.get("postprocessor_overrides", {}),
                to_transition=policy_action_to_transition,
                to_output=transition_to_policy_action,
            ),
        )

    if not isinstance(policy_cfg, DiffusionConfig):
        raise ValueError(f"Unsupported policy config type '{policy_cfg.type}'.")

    from lerobot_dp.policies.diffusion.processor_diffusion import make_diffusion_pre_post_processors

    return make_diffusion_pre_post_processors(
        config=policy_cfg,
        dataset_stats=kwargs.get("dataset_stats"),
        rename_map=kwargs.get("preprocessor_overrides", {})
        .get("rename_observations_processor", {})
        .get("rename_map"),
        device=kwargs.get("preprocessor_overrides", {}).get("device_processor", {}).get("device"),
    )


def make_policy(
    cfg: PreTrainedConfig,
    ds_meta: LeRobotDatasetMetadata | None = None,
    env_cfg: EnvConfig | None = None,
    rename_map: dict[str, str] | None = None,
) -> PreTrainedPolicy:
    if ds_meta is None and env_cfg is None:
        if not cfg.pretrained_path:
            raise ValueError("Either dataset metadata or env config must be provided.")
        features = {**(cfg.input_features or {}), **(cfg.output_features or {})}
    elif bool(ds_meta) == bool(env_cfg):
        raise ValueError("Either dataset metadata or env config must be provided.")
    if cfg.type != "diffusion":
        raise ValueError("lerobot_dp only supports diffusion policies.")

    if ds_meta is not None:
        features = dataset_to_policy_features(ds_meta.features)
    elif env_cfg is not None:
        if env_cfg is None:
            raise ValueError("env_cfg cannot be None when ds_meta is not provided")
        features = env_to_policy_features(env_cfg)
    if rename_map:
        features = {rename_map.get(key, key): value for key, value in features.items()}

    cfg.output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
    if not cfg.input_features:
        cfg.input_features = {key: ft for key, ft in features.items() if key not in cfg.output_features}

    kwargs: dict[str, Any] = {"config": cfg}
    if ds_meta is not None and hasattr(ds_meta, "stats"):
        kwargs["dataset_stats"] = ds_meta.stats
        kwargs["dataset_meta"] = ds_meta

    policy_cls = get_policy_class(cfg.type)
    if cfg.pretrained_path:
        kwargs["pretrained_name_or_path"] = cfg.pretrained_path
        policy = policy_cls.from_pretrained(**kwargs)
    else:
        policy = policy_cls(**kwargs)

    policy.to(cfg.device)
    assert isinstance(policy, torch.nn.Module)
    return policy
