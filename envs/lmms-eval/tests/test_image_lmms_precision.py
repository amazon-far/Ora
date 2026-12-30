import json
import os
import subprocess
import sys

import pytest

from ora.inference.checkpoint import policy_precision
from scripts.eval import run_image_lmms
from scripts.eval.run_image_lmms import parse_args, server_command


def test_custom_checkpoint_reaches_backend_without_precision_override(tmp_path, monkeypatch):
    (tmp_path / "ora_config.json").write_text("{}")
    (tmp_path / "config.json").write_text(json.dumps({"ora_precision": "custom"}))
    (tmp_path / "hf_quant_config.json").write_text("{}")
    monkeypatch.setattr(sys, "argv", ["lmms", "--backend", "sglang", "--checkpoint", str(tmp_path)])

    args = parse_args()
    command = server_command(args, args.checkpoint, os.environ.copy(), tmp_path)

    assert command[command.index("--checkpoint") + 1] == tmp_path
    assert "--precision" not in command
    assert "--media-root" not in command
    assert policy_precision(tmp_path) == "custom"


@pytest.mark.parametrize("location", ["config.json", "hf_quant_config.json"])
def test_legacy_mixed_export_uses_modelopt_metadata(tmp_path, location):
    (tmp_path / "config.json").write_text("{}")
    key = "quantization_config" if location == "config.json" else "quantization"
    (tmp_path / location).write_text(json.dumps({key: {"quant_algo": "NVFP4_AWQ"}}))

    assert policy_precision(tmp_path) == "mixed"


@pytest.mark.parametrize(
    "installed, override, expected",
    [
        ({"cuda-13.0": 0o755}, None, "cuda-13.0"),
        ({"cuda": 0o755, "cuda-13.0": 0o755, "cuda-13.4": 0o755}, None, "cuda-13.4"),
        ({"cuda": 0o755, "cuda-13.0": 0o755, "cuda-13.4": 0o644}, None, "cuda-13.0"),
        ({"cuda": 0o755, "cuda-13.0": 0o644}, None, "cuda"),
        ({}, None, None),
        ({"cuda": 0o644}, "", None),
        ({"cuda-13.4": 0o755}, "custom wheel/cu13", "custom wheel/cu13"),
    ],
)
def test_sglang_launchers_select_same_cuda(tmp_path, monkeypatch, installed, override, expected):
    # Redirect both launchers' system probes so the host's CUDA installation cannot affect the test.
    monkeypatch.setattr(run_image_lmms, "LOCAL_PREFIX", tmp_path)
    for name, mode in installed.items():
        nvcc = tmp_path / name / "bin/nvcc"
        nvcc.parent.mkdir(parents=True)
        nvcc.touch()
        nvcc.chmod(mode)

    # Stand in for Python and print the robot process environment without starting a server.
    python = tmp_path / "python"
    python.write_text('#!/bin/bash\nprintf "%s\\n" "${CUDA_HOME-unset}" "$PATH"\n')
    python.chmod(0o755)
    env = {"PATH": os.defpath, "SGLANG_PYTHON": str(python), "ONE_MODEL_ROOT": str(tmp_path), "TMPDIR": str(tmp_path)}
    if override is not None:
        env["CUDA_HOME"] = str(tmp_path / override) if override else ""
    launcher = tmp_path / "sglang/run.sh"
    launcher.parent.mkdir()
    (tmp_path / "loopback.sh").write_text("enable_loopback() { :; }\n")
    script = (run_image_lmms.ROOT / "serving/sglang/run.sh").read_text()
    launcher.write_text(script.replace("/usr/local/", '"$R"/'))
    robot = subprocess.check_output(["bash", launcher, "checkpoint", "0", "8004"], env=env, text=True)

    (tmp_path / "ora_config.json").write_text("{}")
    monkeypatch.setattr(sys, "argv", ["lmms"])
    server_command(parse_args(), tmp_path, env, tmp_path)
    cuda = str(tmp_path / expected) if expected else None
    path = f"{tmp_path}:{os.defpath}"
    if cuda:
        path = f"{cuda}/bin:{path}"
    assert env.get("CUDA_HOME") == cuda
    assert env["PATH"] == path
    assert robot.splitlines() == [cuda or "unset", path]
