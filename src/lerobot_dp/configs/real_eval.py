from dataclasses import dataclass, field
from pathlib import Path

from lerobot_dp.configs import parser
from lerobot_dp.configs.policies import PreTrainedConfig


@dataclass
class RealEvalConfig:
    policy: PreTrainedConfig | None = None
    adapter_type: str = "mock"
    steps: int = 20
    sleep_s: float = 0.0
    output_dir: Path | None = None
    seed: int | None = 1000
    rename_map: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        policy_path = parser.get_path_arg("policy")
        if policy_path:
            cli_overrides = parser.get_cli_overrides("policy")
            self.policy = PreTrainedConfig.from_pretrained(policy_path, cli_overrides=cli_overrides)
            self.policy.pretrained_path = Path(policy_path)
        if self.output_dir is None:
            self.output_dir = Path("outputs/real_eval")

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        return ["policy"]
