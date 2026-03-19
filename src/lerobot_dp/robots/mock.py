import torch

from lerobot_dp.configs.types import FeatureType, PolicyFeature
from lerobot_dp.robots.base import RobotAdapter


class MockRobotAdapter(RobotAdapter):
    def __init__(
        self,
        observation_features: dict[str, PolicyFeature] | None = None,
        action_feature: PolicyFeature | None = None,
    ):
        self._observation_features = observation_features or {
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
            "observation.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 84, 84)),
        }
        self._action_feature = action_feature or PolicyFeature(type=FeatureType.ACTION, shape=(2,))
        self.last_action = None

    @classmethod
    def from_policy_features(
        cls,
        observation_features: dict[str, PolicyFeature],
        action_feature: PolicyFeature,
    ) -> "MockRobotAdapter":
        return cls(
            observation_features=observation_features,
            action_feature=action_feature,
        )

    @property
    def observation_features(self) -> dict[str, PolicyFeature]:
        return self._observation_features

    @property
    def action_feature(self) -> PolicyFeature:
        return self._action_feature

    def reset(self, seed: int | None = None) -> dict[str, torch.Tensor]:
        del seed
        return self.get_observation()

    def get_observation(self) -> dict[str, torch.Tensor]:
        return {
            key: self._zero_value(feature)
            for key, feature in self.observation_features.items()
        }

    def send_action(self, action: torch.Tensor) -> None:
        self.last_action = action.detach().cpu()

    def close(self) -> None:
        return None

    def _zero_value(self, feature: PolicyFeature) -> torch.Tensor:
        if feature.type is FeatureType.VISUAL:
            return torch.zeros(feature.shape, dtype=torch.uint8)
        return torch.zeros(feature.shape, dtype=torch.float32)
