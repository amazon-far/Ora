"""CPU checks for opt-in SGLang runtime selection and patch isolation."""

import hashlib
import json
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path

import pytest

from serving.sglang import optimized_runtime as runtime
from serving.sglang import serve


@pytest.mark.parametrize(
    "mode,has_draft,expected",
    [
        (None, False, "none"),
        (None, True, "all"),
        ("none", False, "none"),
        ("all", True, "all"),
        ("text-only", True, "text-only"),
    ],
)
def test_speculation(mode, has_draft, expected):
    assert runtime.resolve_speculation(mode, Path("draft") if has_draft else None) == expected


@pytest.mark.parametrize(
    "flags",
    [
        ["--speculation", "none", "--dflash", "draft"],
        ["--speculation", "text-only"],
        ["--speculation", "all"],
        ["--action-tail", "combined", "--benchmark-actions", "output.json", "--probes", "input.npz"],
    ],
)
def test_invalid_cli_exits_before_model_load(monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["serve.py", "--checkpoint", "unused", *flags])
    with pytest.raises(SystemExit) as error:
        serve.main()
    assert error.value.code == 2


@pytest.mark.parametrize(
    "overrides",
    [
        {"speculative_algorithm": None},
        {"speculative_draft_model_path": "/other"},
        {"speculative_num_draft_tokens": 1},
        {"disable_overlap_schedule": False},
        {"enable_mixed_chunk": True},
        {"tp_size": 2},
        {"enable_custom_logit_processor": False},
    ],
)
def test_conflicting_overrides(overrides):
    settings = dict(
        speculative_algorithm="DFLASH", speculative_draft_model_path="/draft", speculative_num_draft_tokens=16
    )
    with pytest.raises(ValueError):
        runtime.engine_overrides(settings, overrides, optimized=True)
    assert runtime.engine_overrides(settings, {"random_seed": 5}, optimized=True) == {**settings, "random_seed": 5}


def test_stock_launch_preserves_engine_overrides():
    settings = {"speculative_num_draft_tokens": 16}
    overrides = {"speculative_num_draft_tokens": 8, "tp_size": 2}
    assert runtime.engine_overrides(settings, overrides, optimized=False) == overrides
    with pytest.raises(ValueError, match="speculative_num_draft_tokens"):
        runtime.engine_overrides(settings, overrides, optimized=False, speculation="all")


@pytest.mark.parametrize("checkout", ["standalone", "nested", "inherited"])
def test_pinned_patch_is_private(tmp_path, monkeypatch, checkout):
    monkeypatch.delenv("GIT_DIR", raising=False)
    monkeypatch.delenv("GIT_WORK_TREE", raising=False)
    root = tmp_path
    if checkout != "standalone":
        subprocess.run(["git", "init", "--quiet"], cwd=tmp_path, check=True)
        root = tmp_path / ".cache" / "ora-sglang-test"
        if checkout == "inherited":
            monkeypatch.setenv("GIT_DIR", str(tmp_path / ".git"))
            monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path))

    source = Path(distribution("sglang").locate_file("sglang"))
    digest = runtime.build_runtime(source, root)
    manifest = runtime.PATCHES / "manifest.json"
    assert digest == hashlib.sha256(manifest.read_bytes()).hexdigest()
    files = json.loads(manifest.read_text())
    assert files["patches"] and files["upstream"] and files["patched"]
    for name, expected in files["upstream"].items():
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == expected
    for name in files["patched"]:
        path = root / "sglang" / name
        compile(path.read_bytes(), name, "exec")


@pytest.mark.parametrize("part", ["upstream", "patches", "patched"])
def test_changed_input_or_result_fails_closed(tmp_path, part):
    source, patches, root = (tmp_path / n for n in ("source", "patches", "root"))
    for directory in (source, patches, root):
        directory.mkdir()
    path = source / "sample.py"
    path.write_text("A = 1\n")
    patch = patches / "feature.patch"
    patch.write_text("--- a/sglang/sample.py\n+++ b/sglang/sample.py\n@@ -1 +1 @@\n-A = 1\n+A = 2\n")
    manifest = {
        "revision": runtime.REVISION,
        "upstream": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()},
        "patches": {patch.name: hashlib.sha256(patch.read_bytes()).hexdigest()},
        "patched": {path.name: hashlib.sha256(b"A = 2\n").hexdigest()},
    }
    manifest[part][next(iter(manifest[part]))] = "invalid"
    (patches / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="Unexpected SGLang source"):
        runtime.build_runtime(source, root, patches)
    assert path.read_text() == "A = 1\n"
