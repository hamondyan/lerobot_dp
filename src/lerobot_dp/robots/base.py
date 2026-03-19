import abc
from typing import Any

import torch

from lerobot_dp.configs.types import PolicyFeature


class RobotAdapter(abc.ABC):
    @property
    @abc.abstractmethod
    def observation_features(self) -> dict[str, PolicyFeature]:
        raise NotImplementedError

    @property
    @abc.abstractmethod
    def action_feature(self) -> PolicyFeature:
        raise NotImplementedError

    @abc.abstractmethod
    def reset(self, seed: int | None = None) -> dict[str, Any]:
        raise NotImplementedError

    @abc.abstractmethod
    def get_observation(self) -> dict[str, Any]:
        raise NotImplementedError

    @abc.abstractmethod
    def send_action(self, action: torch.Tensor) -> None:
        raise NotImplementedError

    @abc.abstractmethod
    def close(self) -> None:
        raise NotImplementedError
