from __future__ import annotations

from typing import Any

from lerobot_dp.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot_dp.envs.configs import EnvConfig, LiberoEnv
from lerobot_dp.envs.utils import env_to_policy_features
from lerobot_dp.processor import PolicyProcessorPipeline
from lerobot_dp.processor.rename_processor import RenameObservationsProcessorStep


def _to_pipeline_features(
    features: dict[str, PolicyFeature],
) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
    observation_features = {
        key: feature for key, feature in features.items() if feature.type is not FeatureType.ACTION
    }
    action_features = {
        key: feature for key, feature in features.items() if feature.type is FeatureType.ACTION
    }
    return {
        PipelineFeatureType.OBSERVATION: observation_features,
        PipelineFeatureType.ACTION: action_features,
    }


def _format_feature(feature: PolicyFeature) -> str:
    return f"{feature.type.value}{feature.shape}"


def _libero_hints(
    missing_keys: list[str],
    mismatched_keys: list[str],
) -> list[str]:
    hints: list[str] = []
    libero_image_keys = {"observation.images.image", "observation.images.image2", "observation.images.wrist_image"}
    if any(key in libero_image_keys for key in missing_keys):
        hints.append(
            "LIBERO envs emit `observation.images.image2` for the wrist camera before rename. "
            "For legacy checkpoints that expect `observation.images.wrist_image`, pass "
            "`--rename_map='{\"observation.images.image2\":\"observation.images.wrist_image\"}'`."
        )
    if any(key in libero_image_keys for key in mismatched_keys):
        hints.append(
            "Existing LIBERO checkpoints and datasets in this repo are aligned to `256x256`. "
            "Set `--env.observation_height=256 --env.observation_width=256` when evaluating them."
        )
    return hints


def validate_policy_env_compatibility(
    *,
    policy_input_features: dict[str, PolicyFeature] | None,
    env_cfg: EnvConfig,
    rename_map: dict[str, str] | None,
    env_preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
) -> None:
    if not policy_input_features:
        return

    pipeline_features = _to_pipeline_features(env_to_policy_features(env_cfg))
    pipeline_features = env_preprocessor.transform_features(pipeline_features)
    rename_pipeline = PolicyProcessorPipeline(
        steps=[RenameObservationsProcessorStep(rename_map=rename_map or {})]
    )
    pipeline_features = rename_pipeline.transform_features(pipeline_features)
    env_observation_features = pipeline_features[PipelineFeatureType.OBSERVATION]

    expected_features = {
        key: feature
        for key, feature in policy_input_features.items()
        if key.startswith("observation.")
    }
    missing_keys: list[str] = []
    mismatched_keys: list[str] = []
    details: list[str] = []

    for key, policy_feature in expected_features.items():
        env_feature = env_observation_features.get(key)
        if env_feature is None:
            missing_keys.append(key)
            continue
        if env_feature.type != policy_feature.type or env_feature.shape != policy_feature.shape:
            mismatched_keys.append(key)
            details.append(
                f"- {key}: env {_format_feature(env_feature)} vs policy {_format_feature(policy_feature)}"
            )

    if not missing_keys and not mismatched_keys:
        return

    lines = ["Environment observations do not match the policy input contract."]
    if missing_keys:
        lines.append("Missing keys after env preprocessing and rename_map:")
        lines.extend(f"- {key}" for key in missing_keys)
    if details:
        lines.append("Shape/type mismatches:")
        lines.extend(details)

    if isinstance(env_cfg, LiberoEnv):
        lines.extend(_libero_hints(missing_keys, mismatched_keys))

    raise ValueError("\n".join(lines))
