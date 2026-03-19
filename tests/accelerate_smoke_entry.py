from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
from accelerate import Accelerator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lerobot_dp.configs.types import FeatureType, PolicyFeature
from lerobot_dp.policies.diffusion import DiffusionConfig, DiffusionPolicy


def build_config() -> DiffusionConfig:
    return DiffusionConfig(
        device="cpu",
        n_obs_steps=2,
        horizon=4,
        n_action_steps=2,
        down_dims=(32, 64),
        kernel_size=3,
        n_groups=4,
        diffusion_step_embed_dim=32,
        num_train_timesteps=8,
        num_inference_steps=2,
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
            "observation.environment_state": PolicyFeature(type=FeatureType.ENV, shape=(4,)),
        },
        output_features={
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(2,)),
        },
        push_to_hub=False,
    )


def build_batch(device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "observation.state": torch.zeros((2, 2, 2), device=device),
        "observation.environment_state": torch.zeros((2, 2, 4), device=device),
        "action": torch.zeros((2, 4, 2), device=device),
        "action_is_pad": torch.zeros((2, 4), dtype=torch.bool, device=device),
    }


def main() -> None:
    accelerator = Accelerator()
    cfg = build_config()
    policy = DiffusionPolicy(cfg)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4)
    policy, optimizer = accelerator.prepare(policy, optimizer)

    batch = build_batch(accelerator.device)
    loss, _ = policy(batch)
    accelerator.backward(loss)
    optimizer.step()
    optimizer.zero_grad()
    accelerator.wait_for_everyone()

    out_dir = Path(os.environ["LEROBOT_DP_ACCELERATE_SMOKE_OUT"])
    out_dir.mkdir(parents=True, exist_ok=True)
    if accelerator.is_main_process:
        accelerator.unwrap_model(policy).save_pretrained(out_dir / "checkpoint")
        with open(out_dir / "result.json", "w") as f:
            json.dump(
                {
                    "loss": float(loss.detach().cpu().item()),
                    "num_processes": accelerator.num_processes,
                },
                f,
                indent=2,
            )


if __name__ == "__main__":
    main()
