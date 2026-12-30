"""Private runtime for the optional Ora streaming paths. Never modify site-packages."""

import atexit
import hashlib
import importlib.metadata
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PATCHES = Path(__file__).with_name("patches")
REVISION = "acdd459769ff56efdf663836657d6b1c4ed5b80d"


def resolve_speculation(requested, draft):
    mode = requested or ("all" if draft else "none")
    if mode == "none" and draft:
        raise ValueError("--speculation none requires omitting --dflash")
    if mode != "none" and not draft:
        raise ValueError(f"--speculation {mode} requires a DFlash2 checkpoint via --dflash")
    return mode


def engine_overrides(settings, overrides, *, optimized, speculation=None):
    """Check the effective settings after --engine-json, including overrides from playground.sh."""
    merged = {**settings, **overrides}
    if not optimized and speculation is None:
        # Stock launches have always allowed --engine-json to override any Engine setting.
        return merged
    for key in ("speculative_algorithm", "speculative_draft_model_path", "speculative_num_draft_tokens"):
        if merged.get(key) != settings.get(key):
            raise ValueError(f"Conflicting --engine-json setting {key}. Use --dflash and --speculation.")
    if optimized:
        for key, expected in {
            "tp_size": 1,
            "dp_size": 1,
            "pp_size": 1,
            "disable_overlap_schedule": True,
            "enable_mixed_chunk": False,
            "enable_streaming_session": True,
            "enable_custom_logit_processor": True,
        }.items():
            if merged.get(key, expected) != expected:
                raise ValueError(f"Ora streaming optimizations require {key}={expected}")
    return merged


def _check_files(root, expected):
    for name, digest in expected.items():
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Unexpected SGLang source for {name}. Reinstall the pinned envs/sglang runtime.")


def apply_patch(root: Path, patch: Path) -> None:
    # Inside a checkout, Git can silently skip paths outside the current directory's prefix.
    env = os.environ.copy()
    env.pop("GIT_DIR", None)
    env.pop("GIT_WORK_TREE", None)
    env["GIT_CEILING_DIRECTORIES"] = str(root.resolve().parent)
    subprocess.run(["git", "apply", "--whitespace=nowarn", str(patch.resolve())], cwd=root, env=env, check=True)


def build_runtime(source: Path, root: Path, patches: Path = PATCHES) -> str:
    """Apply the streaming patches to a process-private copy of the pinned package."""
    manifest = json.loads((patches / "manifest.json").read_text())
    if manifest["revision"] != REVISION:
        raise RuntimeError("The Ora streaming patches do not match the pinned SGLang revision")
    _check_files(source, manifest["upstream"])
    _check_files(patches, manifest["patches"])
    shutil.copytree(source, root / "sglang", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for filename in sorted(manifest["patches"]):
        apply_patch(root, patches / filename)
    _check_files(root / "sglang", manifest["patched"])
    return hashlib.sha256((patches / "manifest.json").read_bytes()).hexdigest()


def activate(*, text_only: bool) -> str:
    """Run before importing SGLang. Spawned workers inherit the same patched package."""
    if "sglang" in sys.modules:
        raise RuntimeError("Start a fresh process before enabling Ora streaming optimizations")
    dist = importlib.metadata.distribution("sglang")
    installed = json.loads(dist.read_text("direct_url.json") or "{}")
    if installed.get("vcs_info", {}).get("commit_id") != REVISION:
        raise RuntimeError(f"Ora streaming optimizations require SGLang {REVISION}")
    directory = tempfile.TemporaryDirectory(prefix="ora-sglang-")
    atexit.register(directory.cleanup)
    digest = build_runtime(Path(dist.locate_file("sglang")), Path(directory.name))
    os.environ["ORA_SGLANG_ACTION_GRAPHS"] = "1" if text_only else "0"
    sys.path.insert(0, directory.name)
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (directory.name, os.getenv("PYTHONPATH"))))
    logging.getLogger(__name__).info("Private SGLang runtime %s manifest SHA-256 %s", REVISION, digest)
    return digest
