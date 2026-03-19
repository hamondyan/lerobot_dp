import json
from pathlib import Path
from typing import Any

from lerobot_dp.configs.types import FeatureType, PolicyFeature
from lerobot_dp.utils.constants import ACTION, OBS_ENV_STATE, OBS_STR


def flatten_dict(d: dict, parent_key: str = "", sep: str = "/") -> dict:
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def unflatten_dict(d: dict, sep: str = "/") -> dict:
    outdict = {}
    for key, value in d.items():
        parts = key.split(sep)
        cur = outdict
        for part in parts[:-1]:
            if part not in cur:
                cur[part] = {}
            cur = cur[part]
        cur[parts[-1]] = value
    return outdict


def load_json(fpath: Path) -> Any:
    with open(fpath) as f:
        return json.load(f)


def write_json(data: dict, fpath: Path) -> None:
    fpath.parent.mkdir(parents=True, exist_ok=True)
    with open(fpath, "w") as f:
        json.dump(data, f, indent=4)


def dataset_to_policy_features(features: dict[str, dict]) -> dict[str, PolicyFeature]:
    policy_features = {}
    for key, ft in features.items():
        shape = tuple(ft["shape"])
        if ft["dtype"] in ["image", "video"]:
            feature_type = FeatureType.VISUAL
            if len(shape) != 3:
                raise ValueError(f"Number of dimensions of {key} != 3 (shape={shape})")
            names = ft["names"]
            if names[2] in ["channel", "channels"]:
                shape = (shape[2], shape[0], shape[1])
        elif key == OBS_ENV_STATE:
            feature_type = FeatureType.ENV
        elif key.startswith(OBS_STR):
            feature_type = FeatureType.STATE
        elif key.startswith(ACTION):
            feature_type = FeatureType.ACTION
        else:
            continue

        policy_features[key] = PolicyFeature(type=feature_type, shape=shape)
    return policy_features


def cycle(iterable):
    while True:
        for item in iterable:
            yield item
