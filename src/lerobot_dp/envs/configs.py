import abc
from dataclasses import dataclass, field

import draccus

from lerobot_dp.configs.types import FeatureType, PolicyFeature
from lerobot_dp.utils.constants import (
    ACTION,
    LIBERO_KEY_EEF_MAT,
    LIBERO_KEY_EEF_POS,
    LIBERO_KEY_EEF_QUAT,
    LIBERO_KEY_GRIPPER_QPOS,
    LIBERO_KEY_GRIPPER_QVEL,
    LIBERO_KEY_JOINTS_POS,
    LIBERO_KEY_JOINTS_VEL,
    LIBERO_KEY_PIXELS_AGENTVIEW,
    LIBERO_KEY_PIXELS_EYE_IN_HAND,
    OBS_ENV_STATE,
    OBS_IMAGE,
    OBS_IMAGES,
    OBS_STATE,
)


@dataclass
class EnvConfig(draccus.ChoiceRegistry, abc.ABC):
    task: str | None = None
    fps: int = 30
    features: dict[str, PolicyFeature] = field(default_factory=dict)
    features_map: dict[str, str] = field(default_factory=dict)
    max_parallel_tasks: int = 1
    disable_env_checker: bool = True

    @property
    def type(self) -> str:
        return self.get_choice_name(self.__class__)

    @property
    def package_name(self) -> str:
        return f"gym_{self.type}"

    @property
    def gym_id(self) -> str:
        return f"{self.package_name}/{self.task}"

    @property
    @abc.abstractmethod
    def gym_kwargs(self) -> dict:
        raise NotImplementedError()


@EnvConfig.register_subclass("pusht")
@dataclass
class PushtEnv(EnvConfig):
    task: str | None = "PushT-v0"
    fps: int = 10
    episode_length: int = 300
    obs_type: str = "pixels_agent_pos"
    render_mode: str = "rgb_array"
    visualization_width: int = 384
    visualization_height: int = 384
    observation_height: int = 384
    observation_width: int = 384
    features: dict[str, PolicyFeature] = field(
        default_factory=lambda: {
            ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,)),
            "agent_pos": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
        }
    )
    features_map: dict[str, str] = field(
        default_factory=lambda: {
            ACTION: ACTION,
            "agent_pos": OBS_STATE,
            "environment_state": OBS_ENV_STATE,
            "pixels": OBS_IMAGE,
        }
    )

    def __post_init__(self):
        if self.obs_type == "pixels_agent_pos":
            self.features["pixels"] = PolicyFeature(
                type=FeatureType.VISUAL,
                shape=(self.observation_height, self.observation_width, 3),
            )
        elif self.obs_type == "environment_state_agent_pos":
            self.features["environment_state"] = PolicyFeature(type=FeatureType.ENV, shape=(16,))

    @property
    def gym_kwargs(self) -> dict:
        return {
            "obs_type": self.obs_type,
            "render_mode": self.render_mode,
            "visualization_width": self.visualization_width,
            "visualization_height": self.visualization_height,
            "max_episode_steps": self.episode_length,
        }


@EnvConfig.register_subclass("libero")
@dataclass
class LiberoEnv(EnvConfig):
    task: str = "libero_10"
    task_ids: list[int] | None = None
    fps: int = 30
    episode_length: int | None = None
    obs_type: str = "pixels_agent_pos"
    render_mode: str = "rgb_array"
    camera_name: str = "agentview_image,robot0_eye_in_hand_image"
    init_states: bool = True
    camera_name_mapping: dict[str, str] | None = None
    # The original LeRobot code path mixes 360 in config defaults with a 256x256 LIBERO runtime.
    # We keep 256 here to stay compatible with the existing LIBERO datasets and checkpoints in this repo.
    observation_height: int = 256
    observation_width: int = 256
    control_mode: str = "relative"
    features: dict[str, PolicyFeature] = field(
        default_factory=lambda: {
            ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
        }
    )
    features_map: dict[str, str] = field(
        default_factory=lambda: {
            ACTION: ACTION,
            LIBERO_KEY_EEF_POS: f"{OBS_STATE}.eef_pos",
            LIBERO_KEY_EEF_QUAT: f"{OBS_STATE}.eef_quat",
            LIBERO_KEY_EEF_MAT: f"{OBS_STATE}.eef_mat",
            LIBERO_KEY_GRIPPER_QPOS: f"{OBS_STATE}.gripper_qpos",
            LIBERO_KEY_GRIPPER_QVEL: f"{OBS_STATE}.gripper_qvel",
            LIBERO_KEY_JOINTS_POS: f"{OBS_STATE}.joint_pos",
            LIBERO_KEY_JOINTS_VEL: f"{OBS_STATE}.joint_vel",
            LIBERO_KEY_PIXELS_AGENTVIEW: f"{OBS_IMAGES}.image",
            LIBERO_KEY_PIXELS_EYE_IN_HAND: f"{OBS_IMAGES}.image2",
        }
    )

    def __post_init__(self):
        self.features[LIBERO_KEY_PIXELS_AGENTVIEW] = PolicyFeature(
            type=FeatureType.VISUAL, shape=(self.observation_height, self.observation_width, 3)
        )
        self.features[LIBERO_KEY_PIXELS_EYE_IN_HAND] = PolicyFeature(
            type=FeatureType.VISUAL, shape=(self.observation_height, self.observation_width, 3)
        )
        if self.obs_type == "pixels_agent_pos":
            self.features[LIBERO_KEY_EEF_POS] = PolicyFeature(type=FeatureType.STATE, shape=(3,))
            self.features[LIBERO_KEY_EEF_QUAT] = PolicyFeature(type=FeatureType.STATE, shape=(4,))
            self.features[LIBERO_KEY_EEF_MAT] = PolicyFeature(type=FeatureType.STATE, shape=(3, 3))
            self.features[LIBERO_KEY_GRIPPER_QPOS] = PolicyFeature(type=FeatureType.STATE, shape=(2,))
            self.features[LIBERO_KEY_GRIPPER_QVEL] = PolicyFeature(type=FeatureType.STATE, shape=(2,))
            self.features[LIBERO_KEY_JOINTS_POS] = PolicyFeature(type=FeatureType.STATE, shape=(7,))
            self.features[LIBERO_KEY_JOINTS_VEL] = PolicyFeature(type=FeatureType.STATE, shape=(7,))

    @property
    def gym_kwargs(self) -> dict:
        return {
            "obs_type": self.obs_type,
            "render_mode": self.render_mode,
            "observation_width": self.observation_width,
            "observation_height": self.observation_height,
            "camera_name_mapping": self.camera_name_mapping,
            "task_ids": self.task_ids,
        }


@EnvConfig.register_subclass("metaworld")
@dataclass
class MetaWorldEnv(EnvConfig):
    task: str = "medium"
    fps: int = 20
    obs_type: str = "pixels_agent_pos"
    camera_name: str = "corner2"
    render_mode: str = "rgb_array"
    observation_width: int = 480
    observation_height: int = 480
    features: dict[str, PolicyFeature] = field(
        default_factory=lambda: {
            ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(4,)),
            "agent_pos": PolicyFeature(type=FeatureType.STATE, shape=(4,)),
            "pixels": PolicyFeature(type=FeatureType.VISUAL, shape=(480, 480, 3)),
        }
    )
    features_map: dict[str, str] = field(
        default_factory=lambda: {
            ACTION: ACTION,
            "agent_pos": OBS_STATE,
            "pixels": OBS_IMAGE,
        }
    )

    @property
    def gym_kwargs(self) -> dict:
        return {
            "obs_type": self.obs_type,
            "camera_name": self.camera_name,
            "render_mode": self.render_mode,
            "observation_width": self.observation_width,
            "observation_height": self.observation_height,
        }
