from dataclasses import dataclass, field


@dataclass
class DisabledImageTransformsConfig:
    enable: bool = False


@dataclass
class DatasetConfig:
    repo_id: str
    root: str | None = None
    episodes: list[int] | None = None
    image_transforms: DisabledImageTransformsConfig = field(
        default_factory=DisabledImageTransformsConfig
    )
    revision: str | None = None
    use_imagenet_stats: bool = True
    video_backend: str = "pyav"
    streaming: bool = False


@dataclass
class WandBConfig:
    enable: bool = False
    disable_artifact: bool = False
    project: str = "lerobot-dp"
    entity: str | None = None
    notes: str | None = None
    run_id: str | None = None
    mode: str | None = None
    add_tags: bool = True


@dataclass
class EvalConfig:
    n_episodes: int = 50
    batch_size: int = 50
    use_async_envs: bool = False

    def __post_init__(self) -> None:
        if self.batch_size > self.n_episodes:
            raise ValueError(
                "eval.batch_size must be <= eval.n_episodes to avoid creating unused environments."
            )
