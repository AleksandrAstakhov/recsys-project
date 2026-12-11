import os
import subprocess
from pathlib import Path

import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("entry", ["run.sh", "scripts/run_a100.sh"])
def test_gpu_launchers_forward_hydra_overrides(tmp_path, entry):
    # Exercise both shell entry points without allocating a GPU or contacting MLC.
    uv = tmp_path / "uv"
    uv.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$CALLS"\n')
    uv.chmod(0o755)
    calls = tmp_path / "calls"
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "CALLS": str(calls)}
    subprocess.run(["bash", ROOT / entry, "task.devices=[0,1]", "task.hours=48"],
                   cwd=tmp_path, env=env, check=True)
    commands = calls.read_text().splitlines()
    assert commands[0] == "sync --locked --extra gpu"
    assert commands[-1] == "run --no-sync python -m recsys task=study task.prepare_data=true task.devices=[0,1] task.hours=48"


def test_mlc_packs_both_launchers():
    job = OmegaConf.load(ROOT / "presets/h100.mlc-job-preset.yml").job
    assert "bash scripts/run_a100.sh" in job.args[-1]
    inputs = {files.src: files.mask.split(";") for files in job.input}
    assert "run.sh" in inputs["./"] and "*.sh" in inputs["./scripts/"]
