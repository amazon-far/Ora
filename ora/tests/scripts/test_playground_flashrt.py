"""Exercise the playground scripts without GPUs, downloads or a user's tmux server."""

import importlib.util
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import flashrt_models
import pytest
from flashrt_models import COMPONENTS, ENTRY, write

from ora.playground.presets import PRESETS

pytestmark = [pytest.mark.cpu, pytest.mark.skipif(sys.platform != "linux", reason="Linux playground scripts")]
ROOT = Path(__file__).resolve().parents[3]
_SPEC = importlib.util.spec_from_file_location("serve_flashrt_for_setup", ROOT / "serving/flashrt/serve.py")
serve = importlib.util.module_from_spec(_SPEC)  # the launcher: what it then asks of what the setup installed
_SPEC.loader.exec_module(serve)
CARDS = {"9.0": ("fp8", "mixed"), "12.0": ("mixed",)}  # the pairs a card is served with (the engine's targets.py)


def _script(path, body):
    path.write_text("#!/bin/bash\nset -eu\n" + body + "\n")
    path.chmod(0o755)


@pytest.fixture
def node(tmp_path):
    for name in (
        "scripts/playground.sh",
        "scripts/playground_setup.sh",
        "ora/playground/presets.py",
        "serving/flashrt/checkpoints.py",  # the setup's check of what a model directory holds, and what it reads
        "ora/__init__.py",
        "ora/inference/__init__.py",
        "ora/inference/checkpoint.py",
    ):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, target)
    tools = tmp_path / "bin"
    tools.mkdir()
    _script(tools / "sleep", ":")
    _script(
        tools / "tmux",
        """
case "$1" in
  new) if [[ $4 == demo-model ]]; then
         echo "engines ready" > "$HOME/logs/demo-model.log"
       else
         echo ORA_NATIVE_READY > "$HOME/logs/demo-flashrt-0.log"
       fi
       echo "${!#}" > "$HOME/command" ;;
  has-session) [[ $LISTENER != exited ]] ;;
  kill-session) echo "$3" > "$HOME/stopped" ;;
esac
""",
    )
    _script(
        tools / "awk",
        """
case "$LISTENER" in
  delayed) if [[ ! -e $HOME/polled ]]; then touch "$HOME/polled"; exit 0; fi ;;
  timeout) exit 0 ;;
  wildcard) echo 00000000:47C3; exit 0 ;;
esac
echo 0100007F:47C3
""",
    )
    # the launcher, asked to validate before any session starts (--print): a stand-in that records what it was asked
    launcher = tmp_path / "serving/flashrt/run.sh"
    launcher.parent.mkdir(parents=True, exist_ok=True)
    _script(
        launcher,
        'echo "$@" >> "$HOME/validated"\n'
        'if [[ " $* " == *" --gpu ${REFUSE_GPU:-none} "* ]]; then echo "serve_flashrt: $REFUSE" >&2; exit 1; fi',
    )
    return {
        "HOME": str(tmp_path),
        "PATH": f"{tools}:{os.defpath}",
        "FLASHRT_PYTHON": sys.executable,
        "PLAYGROUND_NCPU": "1",
        "LISTENER": "ready",
    }


def _launch(node, *args):
    return subprocess.run(
        ["bash", "scripts/playground.sh", "--engine", "flashrt", "--gpus", "0", "--stations", "0", *args],
        env=node,
        cwd=node["HOME"],
        capture_output=True,
        text=True,
        timeout=15,
    )


@pytest.mark.parametrize(
    "listener, message",
    [
        ("ready", "Model ready"),
        ("delayed", "Model ready"),
        ("timeout", "not listening"),
        ("exited", "exited"),
        ("wildcard", "not loopback"),
    ],
)
def test_listener_after_warmup(node, tmp_path, listener, message):
    result = _launch(dict(node, LISTENER=listener))
    assert (result.returncode == 0) == (message == "Model ready"), result.stderr
    assert message in result.stdout + result.stderr
    if listener == "wildcard":
        assert (tmp_path / "stopped").read_text().strip() == "demo-flashrt-0"


def test_real_preset_forwards_optional_sglang_flags(node, tmp_path):
    _script(tmp_path / "bin/nvidia-smi", "echo 9.0")
    policy = write(tmp_path / ".cache/models/policy-fp8", "policy", "fp8")
    draft = write(tmp_path / ".cache/models/dflash2-fp8", "drafter", "fp8")
    flags = ["--speculation", "text-only", "--action-tail", "combined"]
    result = subprocess.run(
        ["bash", "scripts/playground.sh", "--preset", "real", "--gpus", "0", "--stations", "0", "--", *flags],
        env=dict(node, SGLANG_PYTHON=sys.executable),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    args = shlex.split((tmp_path / "command").read_text())
    assert args[args.index("./cluster.sh") + 1] == str(policy)
    assert args[args.index("--dflash") + 1] == str(draft)
    assert args[args.index("--speculation") : args.index("--speculation") + len(flags)] == flags


def test_the_launcher_validates_before_any_session_starts(node, tmp_path):
    """A missing environment, a moved pin, a checkpoint the card is not served with: the launcher says so. The
    playground asks it with each server's command line first, so nothing is left running behind the message."""
    refuse = dict(node, REFUSE_GPU="1", REFUSE="this GPU is served with --precision mixed (got fp8)")
    result = _launch(refuse, "--gpus", "0,1", "--precision", "fp8", "--", "--no-speculate")
    assert result.returncode != 0
    assert "served with --precision mixed" in result.stderr
    assert "FlashRT cannot serve GPU 1" in result.stderr and "nothing was started" in result.stderr
    assert not (tmp_path / "command").exists()  # tmux was not asked for a session
    asked = (tmp_path / "validated").read_text().splitlines()  # every server's own command line, with --print
    assert [line.split()[:5] for line in asked] == [["--print", "--gpu", "0", "--port", "18371"],
                                                    ["--print", "--gpu", "1", "--port", "18372"]]  # fmt: skip
    assert all(line.endswith("--precision fp8 -- --no-speculate") for line in asked)
    (tmp_path / "validated").unlink()
    result = _launch(node, "--model-port", "18400", "--", "--no-speculate", "--budget-ms", "80")
    assert result.returncode == 0, result.stderr
    (asked,) = (tmp_path / "validated").read_text().splitlines()
    assert asked.startswith("--print --gpu 0 --port 18400 ") and asked.endswith(" -- --no-speculate --budget-ms 80")
    assert _served_command(tmp_path) == asked.split()[1:]  # the session runs the command line that was validated


def _served_command(tmp_path):
    """The launcher's arguments in the session tmux was asked for."""
    words = shlex.split((tmp_path / "command").read_text())
    start = next(i for i, word in enumerate(words) if word.endswith("serving/flashrt/run.sh")) + 1
    return words[start : words.index("2>&1", start)]


@pytest.fixture
def engine(node, tmp_path):
    """The launcher itself (run.sh, serve.py) on a node that is set up: the engine's checkout with the entry's
    parser, an H100 as the card (a stand-in for torch), both pairs in the models cache."""
    for name in ("serving/flashrt/run.sh", "serving/flashrt/serve.py", "envs/flashrt/sources.env"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / name, tmp_path / name)
    sources = tmp_path / ".cache/flashrt"
    (sources / "FlashRT/flash_rt").mkdir(parents=True)
    (sources / "FlashRT/flash_rt/libflashrt_hybrid_sm90.so").touch()
    (sources / "FlashRT/torch.py").write_text(
        "class cuda:\n    get_device_capability = staticmethod(lambda index: (9, 0))\n"
    )
    (sources / "FlashRT-Nexus/flashrt_nexus").mkdir(parents=True)
    entry = sources / "FlashRT-Nexus/examples/ora_robot"
    entry.mkdir(parents=True)
    (entry / "serve.py").write_text(ENTRY)
    (entry / "targets.py").write_text(
        "from types import SimpleNamespace\n"
        "def target_for(capability): return SimpleNamespace(library='sm90', precisions=('fp8', 'mixed'))\n"
    )
    for name in ("policy-fp8", "dflash2-fp8", "policy-nvfp4", "dflash2-nvfp4"):
        write(tmp_path / ".cache/models" / name, *COMPONENTS[name])
    return node


@pytest.mark.parametrize(
    "args, reason",
    [
        (["--", "--robots", "8"], "serve_flashrt: --robots cannot follow --: the launcher sets it from --robots"),
        (["--", "--no-speculate", "--max-context-tokens=64"], "serve_flashrt: --max-context-tokens cannot follow --"),
        (["--", "--pol", "/other"], "serve_flashrt: --pol after -- is not an option of the engine's entry"),
        (["--", "--drafter", "none"], "serve_flashrt: --drafter cannot follow --"),
        (["--", "--no-speculat"], "serve_flashrt: --no-speculat after -- is not an option"),
        (["--", "--budget-ms", "soon"], "serve_flashrt: --budget-ms after --: 'soon' is not a number"),
        (["--context", "0"], "serve_flashrt: --context 0: an episode needs more than"),
        (["--model-port", "65536"], "serve_flashrt: --port 65536 is not a TCP port"),
        (["--precision", "mixed", "--checkpoint", ".cache/models/policy-fp8"], "policy-fp8 holds fp8 weights"),
    ],
)
def test_what_the_launcher_refuses_stops_the_playground_before_a_session(engine, tmp_path, args, reason):
    """The pre-check is the real launcher with the server's whole command line, the forwarded options included."""
    result = _launch(engine, *args)
    assert result.returncode != 0
    assert reason in result.stderr and "nothing was started" in result.stderr
    assert not (tmp_path / "command").exists()  # tmux was not asked for a session


def test_the_second_servers_command_line_is_checked_too(engine, tmp_path):
    result = _launch(engine, "--gpus", "0,1", "--model-port", "65535")
    assert result.returncode != 0
    assert "--port 65536 is not a TCP port" in result.stderr and "FlashRT cannot serve GPU 1" in result.stderr
    assert not (tmp_path / "command").exists()


def test_forwarded_engine_options_reach_the_session_that_was_checked(engine, tmp_path):
    result = _launch(engine, "--precision", "mixed", "--", "--no-speculate", "--budget-ms=80", "--host", "0.0.0.0")
    assert result.returncode == 0, result.stderr
    command = _served_command(tmp_path)
    assert command[:4] == ["--gpu", "0", "--port", "18371"] and "--print" not in command
    assert command[-7:] == ["--precision", "mixed", "--", "--no-speculate", "--budget-ms=80", "--host", "0.0.0.0"]


@pytest.fixture
def runner(node, tmp_path):
    runner = tmp_path / "serving/flashrt/run.sh"
    shutil.copy(ROOT / "serving/flashrt/run.sh", runner)
    runner.chmod(0o755)
    # the loopback guard the launcher turns on for a server: a stand-in (the real one compiles a library)
    (tmp_path / "serving/loopback.sh").write_text('enable_loopback() { echo on > "$HOME/guard"; }\n')
    return runner


@pytest.mark.parametrize(
    "shell, config, expected",
    [
        (("/cuda compat:/lib", "PCI_BUS_ID"), "", ("/cuda compat:/lib", "PCI_BUS_ID")),
        ((None, None), "", (None, None)),
        (("", ""), "", ("", "")),
        ((None, None), "readonly LD_LIBRARY_PATH=/compat CUDA_DEVICE_ORDER=PCI_BUS_ID\n", ("/compat", "PCI_BUS_ID")),
        ((None, None), "unset LD_LIBRARY_PATH\nreadonly LD_LIBRARY_PATH CUDA_DEVICE_ORDER\n", (None, None)),
        (
            ("/lib", "FASTEST_FIRST"),
            'LD_LIBRARY_PATH="/compat:$LD_LIBRARY_PATH"\nCUDA_DEVICE_ORDER="$ORDER"\n',
            ("/compat:/lib", "PCI_BUS_ID"),
        ),
        ((None, None), "if [[ $ORDER == stale ]]; then LD_LIBRARY_PATH=/old CUDA_DEVICE_ORDER=old; fi\n", (None, None)),
    ],
    ids=["exported", "unset", "empty", "readonly", "readonly-unset", "resolved-once", "unset-after-reread"],
)
def test_tmux_uses_validated_cuda_environment(node, runner, tmp_path, shell, config, expected):
    python = tmp_path / "python"
    _script(
        python,
        f'if [[ $1 == -c ]]; then exec "{sys.executable}" "$@"; fi\n'
        'if [[ $2 == --print ]]; then env > "$HOME/validated"; else env > "$HOME/actual"; fi',
    )
    node.update(FLASHRT_PYTHON=str(python), ORDER="PCI_BUS_ID")
    names = ("LD_LIBRARY_PATH", "CUDA_DEVICE_ORDER")
    node.update({key: value for key, value in zip(names, shell) if value is not None})
    if config:
        (tmp_path / "playground.env").write_text(config)
    result = _launch(node)
    assert result.returncode == 0, result.stderr
    old = dict(node, LD_LIBRARY_PATH="/stale", CUDA_DEVICE_ORDER="stale", ORDER="stale")
    subprocess.run(["bash", str(tmp_path / "command")], cwd=tmp_path.parent, env=old, check=True, timeout=10)
    for phase in ("validated", "actual"):
        env = dict(line.split("=", 1) for line in (tmp_path / phase).read_text().splitlines())
        assert tuple(env.get(key) for key in names) == expected, phase


def test_conflicting_readonly_cuda_setting_stops_validation(node, runner, tmp_path):
    (tmp_path / "playground.env").write_text('readonly LD_LIBRARY_PATH="/compat:$LD_LIBRARY_PATH"\n')
    result = _launch(dict(node, LD_LIBRARY_PATH="/lib"))
    assert result.returncode != 0
    assert "LD_LIBRARY_PATH: readonly variable" in result.stderr
    assert not (tmp_path / "command").exists()


def test_standalone_launcher_reads_cuda_environment(node, runner, tmp_path):
    python = tmp_path / "python"
    _script(python, 'echo "$LD_LIBRARY_PATH $CUDA_DEVICE_ORDER"')
    (tmp_path / "playground.env").write_text(
        'LD_LIBRARY_PATH="/compat:$LD_LIBRARY_PATH"\nCUDA_DEVICE_ORDER=PCI_BUS_ID\n'
    )
    env = dict(node, FLASHRT_PYTHON=str(python), LD_LIBRARY_PATH="/lib")
    result = subprocess.run([runner, "--print"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "/compat:/lib PCI_BUS_ID"


@pytest.mark.parametrize("custom", [False, True])
def test_tmux_uses_current_paths_even_when_the_server_has_old_values(node, runner, tmp_path, custom):
    paths = {
        "MODELS_DIR": str(tmp_path / ".cache/models"),
        "FLASHRT_SOURCES": str(tmp_path / ".cache/flashrt"),
        "FLASHRT_PYTHON": str(tmp_path / "envs/flashrt/.venv/bin/python"),
        "PLAYGROUND_ENV": str(tmp_path / "playground.env"),
    }
    if custom:
        paths = {key: f"custom files/{key}" for key in paths}
        node.update(PLAYGROUND_ENV=paths["PLAYGROUND_ENV"], ASSETS="custom files")
        config = tmp_path / paths["PLAYGROUND_ENV"]
        config.parent.mkdir()
        config.write_text(
            'MODELS_DIR="$ASSETS/MODELS_DIR"\nFLASHRT_SOURCES="$ASSETS/FLASHRT_SOURCES"\n'
            'FLASHRT_PYTHON="$ASSETS/FLASHRT_PYTHON"\nFRT_SM90_LONG=fp8\nCUDA_DEVICE_ORDER=PCI_BUS_ID\n'
        )
        paths["FRT_SM90_LONG"] = "fp8"
        paths["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    else:
        del node["FLASHRT_PYTHON"]
    python = tmp_path / paths["FLASHRT_PYTHON"]
    python.parent.mkdir(parents=True, exist_ok=True)
    _script(
        python,
        f'if [[ $1 == -c ]]; then exec "{sys.executable}" "$@"; fi\n'
        'if [[ " $* " == *" --print "* ]]; then exit 0; fi\n'  # the validation before the launch
        'env > "$HOME/actual"',
    )
    node["FVK_RTX_FA2"] = "1"  # an engine switch of this launch
    result = _launch(node)
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "actual").exists() and not (tmp_path / "guard").exists()  # validated, nothing served yet
    # The session's command in an older tmux server: other paths, other values of the switches, and switches this
    # launch does not have at all.
    stale = {"FRT_SM90_LONG": "bf16", "FRT_REMOVED_SINCE": "1", "FLASHRT_HYBRID_SM90_LIB": "/stale/lib.so",
             "FLASHRT_THOR_FA4": "0", "FVK_RTX_FA2": "0"}  # fmt: skip
    old = {**node, "ASSETS": "/stale", **stale, **dict.fromkeys(paths, "/stale")}
    subprocess.run(["bash", str(tmp_path / "command")], cwd=tmp_path.parent, env=old, check=True, timeout=10)
    actual = dict(line.split("=", 1) for line in (tmp_path / "actual").read_text().splitlines())
    assert {key: actual[key] for key in paths} == paths
    assert actual["FVK_RTX_FA2"] == "1"
    assert {key for key in stale if key in actual} == {"FVK_RTX_FA2", *(key for key in stale if key in paths)}
    assert (tmp_path / "guard").read_text().strip() == "on"  # a server's listeners are held on loopback


@pytest.mark.parametrize(
    "args, guarded",
    [
        (["--print", "--gpu", "0"], False),
        (["--gpu", "0", "--print", "--", "--no-speculate"], False),
        (["--gpu", "0"], True),
        (["--gpu", "0", "--", "--print"], True),  # after --: not the launcher's --print (which refuses it there)
        (["--checkpoint", "weights --print copy"], True),
    ],
)
def test_only_the_launchers_own_print_leaves_the_loopback_guard_off(node, runner, tmp_path, args, guarded):
    python = tmp_path / "python"
    _script(python, 'printf "%s\\n" "${@:2}" > "$HOME/asked"')
    env = dict(node, FLASHRT_PYTHON=str(python))
    subprocess.run([str(runner), *args], cwd=tmp_path, env=env, check=True, timeout=10)
    assert (tmp_path / "asked").read_text().splitlines() == args
    assert (tmp_path / "guard").exists() == guarded


def test_bf16_is_refused_before_anything_starts(node, tmp_path):
    result = _launch(node, "--precision", "bf16")
    assert result.returncode != 0
    assert "--engine flashrt serves --precision fp8 or mixed" in result.stderr
    assert not (tmp_path / "command").exists()  # no server was started


@pytest.mark.parametrize(
    "args, precision, expected",
    [
        ([], [], []),
        (["--checkpoint", "explicit"], [], ["--skip-policy", "--given-policy", "explicit"]),
        (["--drafter", "explicit"], [], ["--skip-drafter"]),
        (["--checkpoint", "a b", "--drafter", "none"], [],
         ["--skip-policy", "--skip-drafter", "--given-policy", "a b"]),
        (["--precision", "mixed", "--checkpoint", "explicit"], ["--precision", "mixed"],
         ["--skip-policy", "--given-policy", "explicit"]),
    ],
)  # fmt: skip
def test_setup_skips_only_explicit_overrides(node, tmp_path, args, precision, expected):
    """A given policy is also named to the setup, which reads its pair as the launcher will."""
    node.update(CHECKPOINT="old-policy", DRAFTER="old-drafter")
    _script(tmp_path / "scripts/playground_setup.sh", 'printf "%s\\n" "$@" > "$HOME/setup"')
    result = _launch(node, "--setup", *args)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "setup").read_text().splitlines() == ["--flashrt", *precision, "--server-only", *expected]


def _downloads_tools(node):
    """``uv`` and ``nvidia-smi`` stand-ins: the check of a model directory runs the real script, a download leaves
    what the pinned release of each component holds, an environment sync leaves an interpreter."""
    tools = Path(node["HOME"]) / "bin"
    _script(tools / "nvidia-smi", 'echo "$CAPS"')
    _script(
        tools / "uv",
        f"""
if [[ "$*" == *serving/flashrt/checkpoints.py* ]]; then
  [[ -z ${{BROKEN_UV:-}} ]] || exit 3
  while [[ $1 != --script ]]; do shift; done; shift
  exec {sys.executable} "$@"
fi
if [[ $1 == sync ]]; then
  while [[ $1 != --project ]]; do shift; done
  mkdir -p "$2/.venv/bin" && printf '#!/bin/bash\\nexit 0\\n' > "$2/.venv/bin/python" && chmod +x "$2/.venv/bin/python"
  touch "$HOME/synced"
  exit 0
fi
models=""; arguments=("$@")
for ((i = 0; i < $#; i++)); do [[ ${{arguments[i]}} != --models-dir ]] || models=${{arguments[i + 1]}}; done
while [[ $1 != --components ]]; do shift; done; shift
echo "download $*"
components=()
for name in "$@"; do [[ $name == --* ]] && break; components+=("$name"); done
exec {sys.executable} {flashrt_models.__file__} "$models" "${{components[@]}}"
""",
    )


def _setup_models(node, *args):
    _downloads_tools(node)
    return subprocess.run(["bash", "scripts/playground_setup.sh", "--models-only", *args], cwd=node["HOME"], env=node,
                          capture_output=True, text=True, timeout=20, check=True)  # fmt: skip


def _downloads(node, *args):
    """The components a models-only setup downloads."""
    _downloads_tools(node)
    result = subprocess.run(
        ["bash", "scripts/playground_setup.sh", "--models-only", *args],
        cwd=node["HOME"],
        env=node,
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    return [line.split()[1:] for line in result.stdout.splitlines() if line.startswith("download ")]


FP8 = ["policy-fp8", "dflash2-fp8"]
NVFP4 = ["policy-nvfp4", "dflash2-nvfp4"]


@pytest.mark.parametrize(
    "caps, args, expected",
    [
        ("9.0\n9.0", [], [FP8]),
        ("8.0", [], [NVFP4]),
        ("11.0\n12.0", [], [NVFP4]),
        ("8.0\n9.0\n12.0", [], [FP8, NVFP4]),
        ("9.0\n8.0", ["--skip-policy"], [["dflash2-fp8"], ["dflash2-nvfp4"]]),
        ("9.0\n8.0", ["--skip-drafter"], [["policy-fp8"], ["policy-nvfp4"]]),
        ("8.6\n9.0", [], [FP8]),
        ("8.0\n9.0", ["--precision", "mixed"], [NVFP4]),
        ("8.0\n9.0", ["--precision", "fp8"], [FP8]),
    ],
)
def test_setup_installs_distinct_pairs(node, caps, args, expected):
    assert _downloads(dict(node, CAPS=caps), "--flashrt", *args) == expected


def test_sglang_keeps_using_local_weights_after_flashrt_setup(node, tmp_path):
    engine = "--sglang"
    models = tmp_path / ".cache/models"
    write(models / "policy", "policy", None)
    write(models / "dflash2", "drafter", None)
    env = dict(node, CAPS="9.0")
    assert _downloads(env, engine) == []
    for args in (["--flashrt"], [engine, "--flashrt"]):
        error = _refused(env, *args)
        assert "policy-fp8" in error.stderr and "MODELS_DIR" in error.stderr
        assert "download" not in error.stdout
    separate = dict(env, MODELS_DIR=str(tmp_path / "flashrt models"))
    assert _downloads(separate, "--flashrt") == [FP8]
    assert sorted(p.name for p in models.iterdir()) == ["dflash2", "policy"]
    assert _downloads(env, engine) == []


@pytest.mark.parametrize("caps, suffix", [("9.0", "fp8"), ("12.0", "nvfp4"), ("9.0\n12.0", "nvfp4")])
def test_a_drafter_conflict_stops_all_downloads(node, tmp_path, caps, suffix):
    models = tmp_path / ".cache/models"
    write(models / "dflash2", "drafter", None)
    if "\n" in caps:
        write(models / "dflash2-fp8", "drafter", "fp8")
    error = _refused(dict(node, CAPS=caps), "--flashrt")
    assert f"dflash2-{suffix}" in error.stderr and "MODELS_DIR" in error.stderr
    assert "download" not in error.stdout and not list(models.glob("policy*"))


def test_generic_bf16_sources_are_not_copied_to_quantized_directories(node):
    node.update(CAPS="9.0\n8.0", CHECKPOINT_URI="/missing/bf16", DRAFTER_URI="/missing/bf16")
    assert _downloads(node, "--flashrt") == [FP8, NVFP4]


def test_explicit_mixed_policy_and_existing_drafter_are_reused(node, tmp_path):
    source = write(tmp_path / "local nvfp4", "policy", "nvfp4")
    models = tmp_path / ".cache/models"
    write(models / "dflash2-nvfp4", "drafter", "nvfp4")
    node["MIXED_CHECKPOINT_URI"] = str(source)
    for _ in range(2):
        assert _downloads(node, "--flashrt", "--precision", "mixed") == []
        assert (models / "policy-nvfp4/model.safetensors").read_bytes() == (source / "model.safetensors").read_bytes()


def _served(tmp_path, caps, *args):
    """The engine's arguments the real launcher gives for ``args`` on a card of ``caps``, from the setup's cache."""
    options, _ = serve.parse_arguments(list(args))
    models = tmp_path / ".cache/models"
    return serve.engine_arguments(options, precisions=CARDS[caps], preset=PRESETS["abc-sim"], models=models)


@pytest.mark.parametrize(
    "caps, given, installed",
    [
        ("9.0", "policy-nvfp4", "dflash2-nvfp4"),  # an H100 / H200 and only an NVFP4 policy: not the card's FP8 drafter
        ("9.0", "policy-fp8", "dflash2-fp8"),
        ("12.0", "policy-nvfp4", "dflash2-nvfp4"),
    ],
)
def test_the_setup_installs_the_drafter_of_a_given_policys_pair(node, tmp_path, caps, given, installed):
    """playground.sh --setup --checkpoint DIR, nothing in the cache: the launcher finds the drafter it then asks for."""
    policy = write(tmp_path / "given" / given, *COMPONENTS[given])
    with pytest.raises(ValueError, match=f"no DFlash2 drafter in .*{installed}"):
        _served(tmp_path, caps, "--checkpoint", str(policy))
    assert _downloads(dict(node, CAPS=caps), "--flashrt", "--given-policy", str(policy)) == [[installed]]
    arguments = _served(tmp_path, caps, "--checkpoint", str(policy))
    assert arguments[arguments.index("--policy") + 1] == str(policy)
    assert arguments[arguments.index("--drafter") + 1] == str(tmp_path / ".cache/models" / installed)
    assert _downloads(dict(node, CAPS=caps), "--flashrt", "--skip-policy", "--given-policy", str(policy)) == []  # again


def test_a_given_policy_with_a_given_drafter_or_none_installs_no_weights(node, tmp_path):
    policy = write(tmp_path / "given/policy-nvfp4", "policy", "nvfp4")
    drafter = write(tmp_path / "given/dflash2-nvfp4", "drafter", "nvfp4")
    env = dict(node, CAPS="9.0")
    assert _downloads(env, "--flashrt", "--skip-policy", "--skip-drafter", "--given-policy", str(policy)) == []
    assert not (tmp_path / ".cache/models").exists()
    arguments = _served(tmp_path, "9.0", "--checkpoint", str(policy), "--drafter", str(drafter))
    assert arguments[arguments.index("--drafter") + 1] == str(drafter)
    assert "--drafter" not in _served(tmp_path, "9.0", "--checkpoint", str(policy), "--drafter", "none")


def test_a_given_policy_and_the_precision_have_to_agree(node, tmp_path):
    """The setup refuses what the launcher would, before anything is installed."""
    nvfp4 = write(tmp_path / "given/policy-nvfp4", "policy", "nvfp4")
    env = dict(node, CAPS="9.0")
    error = _refused(env, "--flashrt", "--precision", "fp8", "--given-policy", str(nvfp4))
    assert "is the mixed pair, not --precision fp8" in error.stderr and "download" not in error.stdout
    with pytest.raises(ValueError, match="policy-nvfp4 holds nvfp4 weights"):  # the launcher, of the same command
        _served(tmp_path, "9.0", "--precision", "fp8", "--checkpoint", str(nvfp4))
    assert _downloads(env, "--flashrt", "--precision", "mixed", "--given-policy", str(nvfp4)) == [["dflash2-nvfp4"]]
    assert "--drafter" in _served(tmp_path, "9.0", "--precision", "mixed", "--checkpoint", str(nvfp4))


def test_a_given_policy_flashrt_cannot_serve_is_refused_by_the_setup(node, tmp_path):
    env = dict(node, CAPS="9.0")
    bf16 = write(tmp_path / "given/policy", "policy", None)
    error = _refused(env, "--flashrt", "--given-policy", str(bf16))
    assert "holds weights that are not pre-quantized" in error.stderr and "not one it serves" in error.stderr
    error = _refused(env, "--flashrt", "--given-policy", str(tmp_path / "absent"))
    assert "cannot be read as a policy checkpoint" in error.stderr
    # a directory of the pair that is not a whole policy (here the drafter): the launcher's check, by the setup
    drafter = write(tmp_path / "given/dflash2-fp8", "drafter", "fp8")
    error = _refused(env, "--flashrt", "--given-policy", str(drafter))
    assert "dflash2-fp8 is not a complete policy checkpoint" in error.stderr and "cannot be served" in error.stderr
    with pytest.raises(ValueError, match="dflash2-fp8 is not a complete policy checkpoint"):
        _served(tmp_path, "9.0", "--checkpoint", str(drafter))
    # a pair this node's cards are not served with (the launcher: "holds fp8 weights ... serves --precision mixed")
    fp8 = write(tmp_path / "given/policy-fp8", "policy", "fp8")
    error = _refused(dict(node, CAPS="12.0\n8.0"), "--flashrt", "--given-policy", str(fp8))
    assert "is the fp8 pair, which this node's GPUs are not served with" in error.stderr
    with pytest.raises(ValueError, match="policy-fp8 holds fp8 weights"):
        _served(tmp_path, "12.0", "--checkpoint", str(fp8))
    assert not (tmp_path / ".cache/models").exists() and "download" not in error.stdout
    # with a card that is served with it on the node, it is installed (the launcher checks each server's card)
    assert _downloads(dict(node, CAPS="12.0\n9.0"), "--flashrt", "--given-policy", str(fp8)) == [["dflash2-fp8"]]


@pytest.mark.parametrize("engines", [["--sglang", "--flashrt"], ["--sglang"], []])
def test_a_given_policy_is_flashrts_alone(node, tmp_path, engines):
    """Next to another engine --precision says the pair, as before: a given policy does not set that engine's."""
    policy = write(tmp_path / "given/policy-nvfp4", "policy", "nvfp4")
    error = _refused(dict(node, CAPS="9.0"), *engines, "--given-policy", str(policy))
    assert "--given-policy names the policy of a FlashRT server" in error.stderr and "download" not in error.stdout


def _refused(node, *args):
    with pytest.raises(subprocess.CalledProcessError) as error:
        _downloads(node, *args)
    return error.value


@pytest.mark.parametrize(
    "name, stored, message",
    [
        # an earlier --precision fp8 setup of another engine with DRAFTER_URI / CHECKPOINT_URI set (BF16 exports)
        ("dflash2-fp8", None, "dflash2-fp8 holds weights that are not pre-quantized"),
        ("policy-fp8", None, "policy-fp8 holds weights that are not pre-quantized"),
        ("dflash2-fp8", "nvfp4", "dflash2-fp8 holds nvfp4 weights"),
    ],
)
def test_a_cache_of_other_weights_is_refused_before_anything_is_installed(node, tmp_path, name, stored, message):
    models = tmp_path / ".cache/models"
    write(models / name, COMPONENTS[name][0], stored)
    error = _refused(dict(node, CAPS="9.0"), "--flashrt")
    assert message in error.stderr
    assert "MODELS_DIR=<directory> scripts/playground_setup.sh" in error.stderr
    assert "does not hold the weights FlashRT serves at --precision fp8" in error.stderr
    assert "download" not in error.stdout  # the reason is on the terminal before a download starts
    # the same weights in a directory of their own are not in FlashRT's way
    assert _downloads(dict(node, CAPS="9.0", MODELS_DIR=str(tmp_path / "flashrt-models")), "--flashrt") == [FP8]


def test_an_incomplete_cache_is_refused(node, tmp_path):
    drafter = write(tmp_path / ".cache/models/dflash2-nvfp4", "drafter", "nvfp4")
    weights = drafter / "model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-1])
    assert "model.safetensors is incomplete" in _refused(dict(node, CAPS="12.0"), "--flashrt").stderr


def test_next_to_another_engine_the_sources_stay_that_engines(node, tmp_path):
    """--sglang --flashrt: SGLang takes DRAFTER_URI as it does alone (a BF16 export under the fp8 name); FlashRT
    then cannot share that directory and says so. Without sources the two share the pinned FP8 pair."""
    export = write(tmp_path / "bf16 drafter", "drafter", None)
    env = dict(node, CAPS="9.0", DRAFTER_URI=str(export))
    error = _refused(env, "--sglang", "--flashrt")
    models = tmp_path / ".cache/models"
    # a local source is read before it is copied: the reason is on the terminal and nothing was installed
    assert "bf16 drafter holds weights that are not pre-quantized" in error.stderr
    assert "The other engine's source is not the weights FlashRT serves at --precision fp8" in error.stderr
    assert "download" not in error.stdout and not models.exists()
    # SGLang alone takes it as before
    assert _downloads(env, "--sglang") == [["policy-fp8"]]
    assert (models / "dflash2-fp8/model.safetensors").read_bytes() == (export / "model.safetensors").read_bytes()
    assert _downloads(dict(node, CAPS="9.0", MODELS_DIR=str(tmp_path / "shared")), "--sglang", "--flashrt") == [FP8]


def test_next_to_another_engine_the_sources_do_not_reach_flashrts_own_pair(node, tmp_path):
    """A card FlashRT serves with the mixed pair, SGLang beside it with its FP8 default: DRAFTER_URI is
    SGLang's and goes to dflash2-fp8; the NVFP4 pair, which only FlashRT reads here, is the pinned release."""
    export = write(tmp_path / "bf16 drafter", "drafter", None)
    env = dict(node, CAPS="12.0", DRAFTER_URI=str(export), CHECKPOINT_URI=str(write(tmp_path / "bf16", "policy", None)))
    assert _downloads(env, "--sglang", "--flashrt") == [NVFP4]
    models = tmp_path / ".cache/models"
    assert (models / "dflash2-fp8/model.safetensors").read_bytes() == (export / "model.safetensors").read_bytes()
    assert (models / "policy-fp8/config.json").read_text() == (tmp_path / "bf16/config.json").read_text()
    assert COMPONENTS["dflash2-nvfp4"][1] in (models / "dflash2-nvfp4/config.json").read_text()


def test_only_new_directories_that_change_selection_conflict(node, tmp_path):
    models = tmp_path / ".cache/models"
    write(models / "policy", "policy", None)
    write(models / "dflash2", "drafter", None)
    env = dict(node, CAPS="9.0")
    # Mixed always uses policy-nvfp4, even when a local policy exists. An explicit drafter skips its download.
    assert _downloads(env, "--flashrt", "--precision", "mixed", "--skip-drafter") == [["policy-nvfp4"]]
    write(models / "dflash2-fp8", "drafter", "fp8")
    assert _downloads(env, "--flashrt", "--skip-policy") == []
    write(models / "policy-fp8", "policy", "fp8")
    assert _downloads(env, "--flashrt") == []


def test_a_copy_that_stopped_is_resumed_from_its_source(node, tmp_path):
    source = write(tmp_path / "local nvfp4", "policy", "nvfp4")
    partial = write(tmp_path / ".cache/models/policy-nvfp4", "policy", "nvfp4")
    weights = partial / "model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-3])  # no .complete marker: the copy did not finish
    env = dict(node, CAPS="12.0", MIXED_CHECKPOINT_URI=str(source))
    assert _downloads(env, "--flashrt") == [["dflash2-nvfp4"]]
    assert weights.read_bytes() == (source / "model.safetensors").read_bytes() and (partial / ".complete").exists()


def test_the_combined_repository_is_not_flashrts_source(node, tmp_path):
    legacy = dict(node, CAPS="9.0", PLAYGROUND_HF_REPO="org/combined", PLAYGROUND_HF_REVISION="0" * 40)
    # alone: the pinned releases, and the terminal says the variable is not used
    result = _setup_models(legacy, "--flashrt")
    assert result.stdout.count("download policy-fp8 dflash2-fp8\n") == 1 and "--repo" not in result.stdout
    assert "PLAYGROUND_HF_REPO are not used for its pair" in result.stdout
    # next to an engine that installs from it: one models directory cannot hold both
    error = _refused(dict(legacy, MODELS_DIR=str(tmp_path / "second")), "--sglang", "--flashrt")
    assert "PLAYGROUND_HF_REPO names the earlier combined repository" in error.stderr
    assert "download" not in error.stdout
    # a directory that holds its snapshot: the releases would replace it
    held = tmp_path / "third"
    (held / ".current/policy").mkdir(parents=True)
    (held / ".current/policy/one_model_config.json").write_text("{}")
    error = _refused(dict(node, CAPS="9.0", MODELS_DIR=str(held)), "--flashrt")
    assert "holds the snapshot of the earlier combined repository" in error.stderr
    assert "MODELS_DIR=<directory> scripts/playground_setup.sh" in error.stderr


def test_the_image_evaluator_and_flashrt_are_separate_setups(node, tmp_path):
    for args in (["--flashrt"], ["--flashrt", "--precision", "fp8"], ["--sglang", "--flashrt"]):
        result = subprocess.run(["bash", "scripts/playground_setup.sh", "--lmms", *args], cwd=tmp_path,
                                env=dict(node, CAPS="9.0"), capture_output=True, text=True, timeout=20)  # fmt: skip
        assert result.returncode != 0 and "--lmms and --flashrt are separate setups" in result.stderr
        assert not (tmp_path / "logs").exists()  # refused with the options, before the node is touched


def test_models_dir_from_the_env_file_is_named_in_the_remedy(node, tmp_path):
    write(tmp_path / "cache/dflash2-fp8", "drafter", None)
    (tmp_path / "playground.env").write_text(f'MODELS_DIR="{tmp_path}/cache"\n')
    error = _refused(dict(node, CAPS="9.0", MODELS_DIR=str(tmp_path / "elsewhere")), "--flashrt")
    assert f"{tmp_path}/cache/dflash2-fp8 holds weights that are not pre-quantized" in error.stderr  # the file's
    assert f"MODELS_DIR is set in {tmp_path}/playground.env, which is read last" in error.stderr
    assert "PLAYGROUND_ENV" in error.stderr


def test_a_check_that_did_not_run_is_not_reported_as_wrong_weights(node, tmp_path):
    write(tmp_path / ".cache/models/dflash2-fp8", "drafter", "fp8")
    error = _refused(dict(node, CAPS="9.0", BROKEN_UV="1"), "--flashrt")
    assert "cannot check" in error.stderr and "did not run (uv run: exit 3)" in error.stderr
    assert "does not hold the weights" not in error.stderr


def _node_setup(node, *args, install="stand-in", **env):
    """The whole setup (not --models-only) with stand-ins for the node's tools: what happens in the foreground, and
    which steps start. ``install``: the real envs/flashrt/install.sh (its toolkit check) or a stand-in."""
    home = Path(node["HOME"])
    tools = home / "bin"
    _downloads_tools(node)
    for name in ("gcc", "g++", "git", "ffmpeg"):
        _script(tools / name, ":")
    _script(tools / "ldconfig", 'echo "libglib-2.0.so.0 (libc6) => /x"; echo "libavutil.so.60 (libc6) => /x"')
    _script(tools / "nvcc", 'echo "Cuda compilation tools, release ${TOOLKIT:-13.0}, V${TOOLKIT:-13.0}.88"')
    target = home / "envs/flashrt/install.sh"
    target.parent.mkdir(parents=True, exist_ok=True)
    if install == "real":
        shutil.copy(ROOT / "envs/flashrt/install.sh", target)
        shutil.copy(ROOT / "envs/flashrt/sources.env", target.parent / "sources.env")
    else:
        _script(
            target,
            '[[ ${1:-} == --toolkit ]] && exit 0\necho "install python=${FLASHRT_PYTHON:-}" >> "$HOME/installed"',
        )
    return subprocess.run(["bash", "scripts/playground_setup.sh", "--server-only", "--flashrt", *args], cwd=home,
                          env={**node, "CAPS": "9.0", **env}, capture_output=True, text=True, timeout=30)  # fmt: skip


def test_a_cache_is_checked_in_the_foreground_of_a_whole_setup(node, tmp_path):
    write(tmp_path / ".cache/models/dflash2-fp8", "drafter", None)
    result = _node_setup(node)
    assert result.returncode != 0
    assert "dflash2-fp8 holds weights that are not pre-quantized" in result.stderr
    assert "setup models" not in result.stdout and "setup flashrt" not in result.stdout  # no step had started
    assert not (tmp_path / "logs/setup-models.log").exists() and not (tmp_path / "installed").exists()


def test_the_toolkit_is_checked_before_anything_is_installed(node, tmp_path):
    result = _node_setup(node, install="real", TOOLKIT="12.3")
    assert result.returncode != 0
    assert "is CUDA 12; the library links the CUDA 13 runtime" in result.stderr
    assert "setup models" not in result.stdout and "download" not in result.stdout
    assert not (tmp_path / ".cache").exists()  # no checkout, no environment, no weights


def test_a_given_interpreter_is_used_instead_of_the_lockfile_environment(node, tmp_path):
    result = _node_setup(node, FLASHRT_PYTHON=str(tmp_path / "missing/python"))
    assert result.returncode != 0 and "is not executable" in result.stderr
    assert "setup models" not in result.stdout
    result = _node_setup(node, FLASHRT_PYTHON=sys.executable)
    assert result.returncode == 0, result.stderr + result.stdout
    assert (tmp_path / "installed").read_text().strip() == f"install python={sys.executable}"
    assert not (tmp_path / "synced").exists()  # no environment was synced beside the given one
    (tmp_path / "installed").unlink()
    del node["FLASHRT_PYTHON"]
    result = _node_setup(node)
    assert result.returncode == 0, result.stderr + result.stdout
    assert (tmp_path / "synced").exists() and (tmp_path / "installed").exists()


def test_next_to_another_engine_both_default_pairs_are_installed(node):
    # a card FlashRT serves with the mixed pair: SGLang's default pair stays FP8
    assert _downloads(dict(node, CAPS="12.0"), "--sglang", "--flashrt") == [FP8, NVFP4]
    assert _downloads(dict(node, CAPS="12.0", MODELS_DIR=node["HOME"] + "/other"), "--sglang") == [FP8]


def test_unsupported_cards_do_not_trigger_an_arbitrary_download(node):
    with pytest.raises(subprocess.CalledProcessError) as error:
        _downloads(dict(node, CAPS="8.6"), "--flashrt")
    assert "no supported FlashRT GPUs" in error.value.stderr
