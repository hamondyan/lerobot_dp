from __future__ import annotations

import logging
import os
import re
from glob import glob
from pathlib import Path

from termcolor import colored

from lerobot_dp.configs.train import TrainPipelineConfig
from lerobot_dp.utils.constants import PRETRAINED_MODEL_DIR


def cfg_to_group(
    cfg: TrainPipelineConfig,
    *,
    return_list: bool = False,
    truncate_tags: bool = False,
    max_tag_length: int = 64,
) -> list[str] | str:
    def _maybe_truncate(tag: str) -> str:
        return tag if len(tag) <= max_tag_length else tag[:max_tag_length]

    tags = [f"policy:{cfg.policy.type}", f"seed:{cfg.seed}"]
    tags.append(f"dataset:{cfg.dataset.repo_id}")
    if cfg.env is not None:
        tags.append(f"env:{cfg.env.type}")
    if truncate_tags:
        tags = [_maybe_truncate(tag) for tag in tags]
    return tags if return_list else "-".join(tags)


def get_wandb_run_id_from_filesystem(log_dir: Path) -> str:
    paths = glob(str(log_dir / "wandb" / "latest-run" / "run-*"))
    if len(paths) != 1:
        raise RuntimeError("Couldn't recover the previous WandB run id for resume.")
    match = re.search(r"run-([^\.]+).wandb", Path(paths[0]).name)
    if match is None:
        raise RuntimeError("Couldn't recover the previous WandB run id for resume.")
    return match.groups()[0]


def get_safe_wandb_artifact_name(name: str) -> str:
    return name.replace(":", "_").replace("/", "_")


class WandBLogger:
    def __init__(self, cfg: TrainPipelineConfig):
        self.cfg = cfg.wandb
        self.log_dir = cfg.output_dir
        self.job_name = cfg.job_name
        self.env_fps = cfg.env.fps if cfg.env else None
        self._group = cfg_to_group(cfg)

        os.environ["WANDB_SILENT"] = "true"
        import wandb

        wandb_run_id = (
            cfg.wandb.run_id
            if cfg.wandb.run_id
            else get_wandb_run_id_from_filesystem(self.log_dir)
            if cfg.resume
            else None
        )
        mode = self.cfg.mode if self.cfg.mode in {"online", "offline", "disabled"} else "online"
        wandb.init(
            id=wandb_run_id,
            project=self.cfg.project,
            entity=self.cfg.entity,
            name=self.job_name,
            notes=self.cfg.notes,
            tags=cfg_to_group(cfg, return_list=True, truncate_tags=True) if self.cfg.add_tags else None,
            dir=self.log_dir,
            config=cfg.to_dict(),
            save_code=False,
            job_type="train_eval",
            resume="must" if cfg.resume else None,
            mode=mode,
        )
        cfg.wandb.run_id = wandb.run.id
        self._wandb_custom_step_keys: set[str] = set()
        logging.info(colored("Logs will be synced with wandb.", "blue", attrs=["bold"]))
        run_url = wandb.run.get_url()
        if run_url:
            logging.info(f"Track this run --> {colored(run_url, 'yellow', attrs=['bold'])}")
        else:
            logging.info("WandB is active without a public run URL (for example offline mode).")
        self._wandb = wandb

    def log_policy(self, checkpoint_dir: Path) -> None:
        if self.cfg.disable_artifact:
            return

        artifact_name = get_safe_wandb_artifact_name(f"{self._group}-{checkpoint_dir.name}")
        artifact = self._wandb.Artifact(artifact_name, type="model")
        artifact.add_dir(checkpoint_dir / PRETRAINED_MODEL_DIR)
        self._wandb.log_artifact(artifact)

    def log_dict(
        self,
        payload: dict,
        step: int | None = None,
        *,
        mode: str = "train",
        custom_step_key: str | None = None,
    ) -> None:
        if mode not in {"train", "eval"}:
            raise ValueError(mode)
        if step is None and custom_step_key is None:
            raise ValueError("Either `step` or `custom_step_key` must be provided.")

        if custom_step_key is not None:
            metric_name = f"{mode}/{custom_step_key}"
            if metric_name not in self._wandb_custom_step_keys:
                self._wandb_custom_step_keys.add(metric_name)
                self._wandb.define_metric(metric_name, hidden=True)

        for key, value in payload.items():
            if not isinstance(value, (int, float, str)):
                continue

            if custom_step_key is not None:
                self._wandb.log(
                    {
                        f"{mode}/{key}": value,
                        f"{mode}/{custom_step_key}": payload[custom_step_key],
                    }
                )
            else:
                self._wandb.log({f"{mode}/{key}": value}, step=step)

    def log_video(self, video_path: str, step: int, *, mode: str = "train") -> None:
        if mode not in {"train", "eval"}:
            raise ValueError(mode)
        if not Path(video_path).is_file():
            return
        wandb_video = self._wandb.Video(video_path, fps=self.env_fps, format="mp4")
        self._wandb.log({f"{mode}/video": wandb_video}, step=step)

    def finish(self) -> None:
        self._wandb.finish()
