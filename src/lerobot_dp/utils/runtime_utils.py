from __future__ import annotations

from typing import Any

import torch

from lerobot_dp.configs.policies import PreTrainedConfig


def _as_device_type(device: str | torch.device | None) -> str | None:
    if device is None:
        return None
    if isinstance(device, torch.device):
        return device.type
    return str(device)


def build_runtime_processor_kwargs(
    policy_cfg: PreTrainedConfig,
    *,
    device: str | torch.device | None = None,
    rename_map: dict[str, str] | None = None,
    dataset_stats: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    processor_kwargs: dict[str, Any] = {}
    postprocessor_kwargs: dict[str, Any] = {}
    preprocessor_overrides: dict[str, Any] = {}
    device_type = _as_device_type(device)
    if device_type is not None:
        preprocessor_overrides["device_processor"] = {"device": device_type}

    if rename_map is not None:
        preprocessor_overrides["rename_observations_processor"] = {"rename_map": rename_map}

    if policy_cfg.pretrained_path is None:
        if dataset_stats is not None:
            processor_kwargs["dataset_stats"] = dataset_stats
        if preprocessor_overrides:
            processor_kwargs["preprocessor_overrides"] = preprocessor_overrides
        return processor_kwargs, postprocessor_kwargs

    if dataset_stats is not None:
        preprocessor_overrides["normalizer_processor"] = {
            "stats": dataset_stats,
            "features": {
                **(policy_cfg.input_features or {}),
                **(policy_cfg.output_features or {}),
            },
            "norm_map": policy_cfg.normalization_mapping,
        }
        postprocessor_kwargs["postprocessor_overrides"] = {
            "unnormalizer_processor": {
                "stats": dataset_stats,
                "features": policy_cfg.output_features or {},
                "norm_map": policy_cfg.normalization_mapping,
            }
        }

    if preprocessor_overrides:
        processor_kwargs["preprocessor_overrides"] = preprocessor_overrides

    return processor_kwargs, postprocessor_kwargs
