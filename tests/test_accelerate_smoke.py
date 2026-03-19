from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import torch


def test_accelerate_two_process_smoke(tmp_path: Path):
    output_dir = tmp_path / "accelerate"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    env["LEROBOT_DP_ACCELERATE_SMOKE_OUT"] = str(output_dir)

    launch_args = [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
    ]
    if torch.cuda.device_count() >= 2:
        launch_args.extend(["--multi_gpu", "--gpu_ids=0,1"])
    else:
        launch_args.append("--cpu")
    launch_args.extend(
        [
            "--num_processes=2",
            str(Path(__file__).resolve().with_name("accelerate_smoke_entry.py")),
        ]
    )

    subprocess.run(
        launch_args,
        check=True,
        env=env,
        cwd=Path(__file__).resolve().parents[2],
        timeout=240,
    )

    result_path = output_dir / "result.json"
    assert result_path.is_file()
    with open(result_path) as f:
        result = json.load(f)
    assert result["num_processes"] == 2
    assert (output_dir / "checkpoint" / "model.safetensors").is_file()
