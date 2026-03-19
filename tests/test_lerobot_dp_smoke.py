from pathlib import Path
import sys

import draccus
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lerobot_dp.cli.eval_real import eval_real
from lerobot_dp.configs.default import DatasetConfig, WandBConfig
from lerobot_dp.configs.policies import PreTrainedConfig
from lerobot_dp.configs.real_eval import RealEvalConfig
from lerobot_dp.configs.train import TrainPipelineConfig
from lerobot_dp.configs.types import FeatureType, PolicyFeature
from lerobot_dp.envs.configs import LiberoEnv
from lerobot_dp.envs.factory import make_env, make_env_pre_post_processors
from lerobot_dp.envs.validation import validate_policy_env_compatibility
from lerobot_dp.policies.diffusion import DiffusionConfig, DiffusionPolicy
from lerobot_dp.policies.factory import make_policy, make_pre_post_processors
from lerobot_dp.processor import PolicyProcessorPipeline
from lerobot_dp.utils.wandb_utils import WandBLogger


def _stats() -> dict[str, dict[str, torch.Tensor]]:
    return {
        "observation.state": {
            "min": torch.full((2,), -1.0),
            "max": torch.full((2,), 1.0),
        },
        "observation.environment_state": {
            "min": torch.full((4,), -1.0),
            "max": torch.full((4,), 1.0),
        },
        "action": {
            "min": torch.full((2,), -1.0),
            "max": torch.full((2,), 1.0),
        },
    }


def _make_checkpoint(tmp_path: Path) -> Path:
    ckpt_dir = tmp_path / "pretrained_model"
    cfg = DiffusionConfig(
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
    policy = DiffusionPolicy(cfg)
    preprocessor, postprocessor = make_pre_post_processors(cfg, dataset_stats=_stats())
    policy.save_pretrained(ckpt_dir)
    preprocessor.save_pretrained(ckpt_dir)
    postprocessor.save_pretrained(ckpt_dir)
    return ckpt_dir


def test_can_load_local_checkpoint(tmp_path: Path):
    ckpt_dir = _make_checkpoint(tmp_path)
    cfg = PreTrainedConfig.from_pretrained(str(ckpt_dir))
    cfg.pretrained_path = ckpt_dir
    policy = make_policy(cfg=cfg, ds_meta=None, env_cfg=None)
    assert policy.config.type == "diffusion"
    assert policy.config.device == "cpu"


def test_processor_pipeline_roundtrip(tmp_path: Path):
    ckpt_dir = _make_checkpoint(tmp_path)
    pipeline = PolicyProcessorPipeline.from_pretrained(
        pretrained_model_name_or_path=ckpt_dir,
        config_filename="policy_preprocessor.json",
    )
    sample = {
        "observation.state": torch.zeros(2),
        "observation.environment_state": torch.zeros(4),
    }
    output = pipeline(sample)
    assert "observation.state" in output
    assert output["observation.state"].shape[0] == 1


def test_pretrained_config_cli_override(tmp_path: Path):
    ckpt_dir = _make_checkpoint(tmp_path)
    cfg = PreTrainedConfig.from_pretrained(
        str(ckpt_dir),
        cli_overrides=["--num_inference_steps=1", "--device=cpu"],
    )
    assert cfg.num_inference_steps == 1
    assert cfg.device == "cpu"


def test_mock_real_eval_smoke(tmp_path: Path):
    ckpt_dir = _make_checkpoint(tmp_path)
    cfg = RealEvalConfig(
        steps=2,
        output_dir=tmp_path / "real_eval",
        policy=PreTrainedConfig.from_pretrained(str(ckpt_dir)),
    )
    cfg.policy.pretrained_path = ckpt_dir
    eval_real(cfg)
    assert (cfg.output_dir / "real_eval_info.json").is_file()


def test_train_config_parses_wandb_overrides():
    cfg = draccus.parse(
        config_class=TrainPipelineConfig,
        args=[
            "--dataset.repo_id=dummy/repo",
            "--policy.type=diffusion",
            "--policy.device=cpu",
            "--wandb.enable=true",
            "--wandb.project=lerobot-dp-tests",
            "--wandb.mode=offline",
            "--wandb.add_tags=false",
        ],
    )
    assert cfg.wandb.enable is True
    assert cfg.wandb.project == "lerobot-dp-tests"
    assert cfg.wandb.mode == "offline"
    assert cfg.wandb.add_tags is False


def test_wandb_offline_resume_restores_run_id(tmp_path: Path):
    run_dir = tmp_path / "wandb_run"
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="dummy/repo"),
        policy=DiffusionConfig(device="cpu", push_to_hub=False),
        output_dir=run_dir,
        job_name="wandb-offline-test",
        wandb=WandBConfig(enable=True, project="lerobot-dp-tests", mode="offline"),
    )
    logger = WandBLogger(cfg)
    first_run_id = cfg.wandb.run_id
    assert first_run_id is not None
    logger.log_dict({"loss": 1.0}, step=1)
    logger.finish()

    resume_cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="dummy/repo"),
        policy=DiffusionConfig(device="cpu", push_to_hub=False),
        output_dir=run_dir,
        job_name="wandb-offline-test",
        resume=True,
        wandb=WandBConfig(enable=True, project="lerobot-dp-tests", mode="offline"),
    )
    resume_logger = WandBLogger(resume_cfg)
    assert resume_cfg.wandb.run_id == first_run_id
    resume_logger.finish()


def test_libero_task_ids_are_forwarded(monkeypatch):
    import lerobot_dp.envs.libero as libero_module

    captured = {}

    def fake_create_libero_envs(**kwargs):
        captured.update(kwargs)
        return {"libero": {0: "stub"}}

    monkeypatch.setattr(libero_module, "create_libero_envs", fake_create_libero_envs)
    cfg = LiberoEnv(task="libero_spatial", task_ids=[0, 2])
    envs = make_env(cfg, n_envs=1)

    assert envs == {"libero": {0: "stub"}}
    assert captured["gym_kwargs"]["task_ids"] == [0, 2]
    assert "camera_name" not in captured["gym_kwargs"]
    assert captured["camera_name"] == "agentview_image,robot0_eye_in_hand_image"
    assert captured["control_mode"] == "relative"


def test_libero_validation_reports_rename_and_resolution_hints():
    env_cfg = LiberoEnv(task="libero_spatial", observation_height=128, observation_width=128)
    policy_cfg = DiffusionConfig(device="cpu")
    env_preprocessor, _ = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)

    policy_features = {
        "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
        "observation.images.wrist_image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
    }

    with pytest.raises(ValueError) as exc_info:
        validate_policy_env_compatibility(
            policy_input_features=policy_features,
            env_cfg=env_cfg,
            rename_map={},
            env_preprocessor=env_preprocessor,
        )

    message = str(exc_info.value)
    assert "rename_map" in message
    assert "256x256" in message
