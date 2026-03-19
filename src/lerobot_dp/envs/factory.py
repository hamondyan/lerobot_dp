import importlib
from typing import Any

import gymnasium as gym
from gymnasium.envs.registration import registry as gym_registry

from lerobot_dp.configs.policies import PreTrainedConfig
from lerobot_dp.envs.configs import EnvConfig, LiberoEnv, MetaWorldEnv, PushtEnv
from lerobot_dp.processor import ProcessorStep
from lerobot_dp.processor.env_processor import LiberoProcessorStep
from lerobot_dp.processor.pipeline import PolicyProcessorPipeline


def make_env_config(env_type: str, **kwargs) -> EnvConfig:
    if env_type == "pusht":
        return PushtEnv(**kwargs)
    if env_type == "libero":
        return LiberoEnv(**kwargs)
    if env_type == "metaworld":
        return MetaWorldEnv(**kwargs)
    raise ValueError(f"Env type '{env_type}' is not available.")


def make_env_pre_post_processors(
    env_cfg: EnvConfig,
    policy_cfg: PreTrainedConfig,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
]:
    del policy_cfg
    preprocessor_steps: list[ProcessorStep] = []
    postprocessor_steps: list[ProcessorStep] = []
    if isinstance(env_cfg, LiberoEnv):
        preprocessor_steps.append(LiberoProcessorStep())
    return PolicyProcessorPipeline(steps=preprocessor_steps), PolicyProcessorPipeline(
        steps=postprocessor_steps
    )


def make_env(
    cfg: EnvConfig,
    n_envs: int = 1,
    use_async_envs: bool = False,
) -> dict[str, dict[int, gym.vector.VectorEnv]]:
    if n_envs < 1:
        raise ValueError("`n_envs` must be at least 1")

    env_cls = gym.vector.AsyncVectorEnv if use_async_envs else gym.vector.SyncVectorEnv

    if isinstance(cfg, LiberoEnv):
        from lerobot_dp.envs.libero import create_libero_envs

        if cfg.task is None:
            raise ValueError("LiberoEnv requires `task` to be specified.")
        return create_libero_envs(
            task=cfg.task,
            n_envs=n_envs,
            camera_name=cfg.camera_name,
            init_states=cfg.init_states,
            gym_kwargs=cfg.gym_kwargs,
            env_cls=env_cls,
            control_mode=cfg.control_mode,
            episode_length=cfg.episode_length,
        )

    if isinstance(cfg, MetaWorldEnv):
        from lerobot_dp.envs.metaworld import create_metaworld_envs

        if cfg.task is None:
            raise ValueError("MetaWorldEnv requires `task` to be specified.")
        return create_metaworld_envs(
            task=cfg.task,
            n_envs=n_envs,
            gym_kwargs=cfg.gym_kwargs,
            env_cls=env_cls,
        )

    if cfg.gym_id not in gym_registry:
        importlib.import_module(cfg.package_name)

    def _make_one():
        return gym.make(cfg.gym_id, disable_env_checker=cfg.disable_env_checker, **(cfg.gym_kwargs or {}))

    vec = env_cls([_make_one for _ in range(n_envs)], autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    return {cfg.type: {0: vec}}
