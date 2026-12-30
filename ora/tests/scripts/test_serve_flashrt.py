"""CPU tests for the FlashRT server entry point (serving/flashrt/serve.py): no FlashRT checkout, no GPU."""

import argparse
import ast
import importlib.util
import os
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from flashrt_models import COMPONENTS, ENTRY, safetensors, write

from ora.playground.presets import PRESETS

pytestmark = pytest.mark.cpu

_PATH = Path(__file__).resolve().parents[3] / "serving" / "flashrt" / "serve.py"
_SPEC = importlib.util.spec_from_file_location("serve_flashrt", _PATH)
serve = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(serve)


@pytest.fixture
def models(tmp_path):
    for name in ("policy-fp8", "dflash2-fp8", "policy-nvfp4", "dflash2-nvfp4"):
        write(tmp_path / name, *COMPONENTS[name])
    return tmp_path


def _arguments(argv, models, precisions=("fp8", "mixed"), preset=None):
    options, extra = serve.parse_arguments(argv)
    arguments = serve.engine_arguments(
        options, precisions=precisions, preset=PRESETS[preset or options.preset], models=models
    )
    return arguments, extra


def _value(arguments, name):
    return [arguments[i + 1] for i, a in enumerate(arguments) if a == name]


@pytest.fixture
def entry(tmp_path):
    path = tmp_path / "engine_entry.py"
    path.write_text(ENTRY)
    return path


def _entry_reads(arguments):
    """What the entry's own parser makes of ``arguments`` (``None``: it stops with a usage error)."""
    scope = {}
    exec(ENTRY, scope)
    try:
        return vars(scope["parser"]().parse_args(arguments))
    except SystemExit:
        return None


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_preset_gives_cameras_decode_options_and_context(models, preset):
    arguments, _ = _arguments(["--preset", preset], models)
    cameras = PRESETS[preset]["camera_shapes"]
    assert _value(arguments, "--camera") == [f"{key}={shape}" for key, shape in zip(serve.CAMERAS, cameras)]
    decode = PRESETS[preset]["decode"]
    for option, key in (
        ("--text-temperature", "text_temperature"),
        ("--text-top-k", "text_top_k"),
        ("--action-temperature", "action_temperature"),
        ("--action-top-k", "action_top_k"),
    ):
        assert _value(arguments, option) == [str(decode[key])]
    assert _value(arguments, "--max-context-tokens") == [str(PRESETS[preset]["serving"]["context"])]
    assert _value(arguments, "--max-text-tokens") == [str(PRESETS[preset]["serving"]["max_text_tokens"])]


def test_card_decides_the_default_checkpoints(models):
    hopper, _ = _arguments([], models, precisions=("fp8", "mixed"))
    assert _value(hopper, "--policy") == [str(models / "policy-fp8")]
    assert _value(hopper, "--drafter") == [str(models / "dflash2-fp8")]
    other, _ = _arguments([], models, precisions=("mixed",))
    assert _value(other, "--policy") == [str(models / "policy-nvfp4")]
    assert _value(other, "--drafter") == [str(models / "dflash2-nvfp4")]
    mixed, _ = _arguments(["--precision", "mixed"], models, precisions=("fp8", "mixed"))
    assert _value(mixed, "--policy") == [str(models / "policy-nvfp4")]


def test_precision_outside_the_cards_is_refused(models):
    with pytest.raises(ValueError, match="served with --precision mixed"):
        _arguments(["--precision", "fp8"], models, precisions=("mixed",))


def test_a_given_policy_says_which_pair_it_is(models):
    nvfp4 = ["--checkpoint", str(models / "policy-nvfp4"), "--drafter", str(models / "dflash2-nvfp4")]
    # a card that serves both pairs (H100 / H200): the NVFP4 pair by its directories, without --precision
    arguments, _ = _arguments(nvfp4, models, precisions=("fp8", "mixed"))
    assert _value(arguments, "--policy") == [str(models / "policy-nvfp4")]
    assert _value(arguments, "--drafter") == [str(models / "dflash2-nvfp4")]
    # the drafter of the other pair: what to give is said, not a models directory (these were given)
    with pytest.raises(ValueError, match="dflash2-nvfp4 holds nvfp4 weights") as error:
        _arguments(["--checkpoint", str(models / "policy-fp8"), "--drafter", str(models / "dflash2-nvfp4")], models)
    assert str(error.value).endswith("Give a directory of the fp8 pair, or --precision mixed.")
    assert "MODELS_DIR" not in str(error.value)
    # a card that serves one pair
    with pytest.raises(ValueError, match="policy-fp8 holds fp8 weights") as error:
        _arguments(["--checkpoint", str(models / "policy-fp8")], models, precisions=("mixed",))
    assert str(error.value).endswith("Give a directory of the mixed pair.")
    # --precision decides when it is given
    with pytest.raises(ValueError, match="policy-nvfp4 holds nvfp4 weights"):
        _arguments(["--precision", "fp8", *nvfp4], models)


def test_the_setup_is_told_the_pair_with_the_launchers_reading(models, tmp_path, capsys):
    """``checkpoints.py pair policy=DIR``: what the setup asks, for the drafter to install next to a given policy."""
    pair = serve.checkpoints.main
    for name, held in (("policy-nvfp4", "mixed"), ("policy-fp8", "fp8")):
        assert pair(["pair", f"policy={models / name}"]) == 0
        assert capsys.readouterr().out.split() == [held] == [serve.checkpoints.precision_of(models / name, "policy")]
    assert pair(["pair", f"policy={write(tmp_path / 'bf16', 'policy', None)}"]) == 1
    assert "holds weights that are not pre-quantized" in capsys.readouterr().err
    (models / "policy-fp8/config.json").write_text('{"ora_precision": "bf16"}')
    assert pair(["pair", f"policy={models / 'policy-fp8'}"]) == 1
    assert "holds bf16 weights" in capsys.readouterr().err
    assert pair(["pair", f"policy={tmp_path / 'absent'}"]) == 1
    assert "cannot be read as a policy checkpoint" in capsys.readouterr().err
    both = ["pair", f"policy={models}", f"drafter={models}"]
    for usage in (["pair"], ["pair", "policy="], both, ["pair", "other=x"]):
        assert pair(usage) == 2
        assert "checkpoints.py pair policy=<directory>" in capsys.readouterr().err


def test_the_context_has_to_hold_a_reasoning_turn(models):
    cap = PRESETS["abc-sim"]["serving"]["max_text_tokens"]
    for context in (-1, 0, 1, cap):  # (0 is a context that was given, not the preset's)
        with pytest.raises(ValueError, match=f"--context {context}: an episode needs more than the {cap} tokens"):
            _arguments(["--preset", "abc-sim", "--context", str(context)], models)
    arguments, _ = _arguments(["--preset", "abc-sim", "--context", str(cap + 1)], models)
    assert _value(arguments, "--max-context-tokens") == [str(cap + 1)]
    arguments, _ = _arguments(["--preset", "abc-sim"], models)
    assert _value(arguments, "--max-context-tokens") == [str(PRESETS["abc-sim"]["serving"]["context"])]


@pytest.mark.parametrize("option, message", [
    (["--port", "0"], "--port 0 is not a TCP port"),
    (["--port", "65536"], "--port 65536 is not a TCP port"),
    (["--port", "-1"], "--port -1 is not a TCP port"),
    (["--robots", "0"], "--robots 0: at least one robot"),
])  # fmt: skip
def test_a_port_and_a_number_of_robots_the_server_cannot_have_are_refused(models, option, message):
    with pytest.raises(ValueError, match=message):
        _arguments(option, models)


BASE = ["--policy", "/checked/policy", "--port", "18371", "--embodiment-id", "checked", "--camera", "a=1x2",
        "--text-temperature", "0.5", "--text-top-k", "10", "--action-temperature", "0.05", "--action-top-k", "25",
        "--max-context-tokens", "131072", "--max-text-tokens", "2048", "--robots", "1",
        "--drafter", "/checked/drafter"]  # fmt: skip


@pytest.mark.parametrize("extra", [
    ["--no-speculate"],
    ["--latency-trace", "/logs/trace.jsonl", "--serial-jpeg"],
    ["--budget-ms=80", "--phase-hold-ms", "-.5"],
    ["--budget-ms", "-1"],
    ["--max-image-tokens", "0", "--startup-warmup-turns", "1"],
    ["--startup-warmup-prompt", "pick up the cup", "--startup-warmup-prompt="],
    ["--fleet", "--no-batch", "--no-graphs"],
    ["--host", "0.0.0.0", "--host=::"],
])  # fmt: skip
def test_options_of_the_engine_are_forwarded_as_written(entry, extra):
    """What follows ``--`` reaches the entry, which reads every value the launcher set as the launcher set it."""
    assert serve.forwarded(extra, entry) == extra
    checked, served = _entry_reads(BASE), _entry_reads([*BASE, *extra, "--host", "127.0.0.1"])
    owned = [name.removeprefix("--").replace("-", "_") for name in serve.OWNED]
    assert served is not None and [served[name] for name in owned] == [checked[name] for name in owned]
    assert served["host"] == "127.0.0.1"


@pytest.mark.parametrize("extra, message", [
    # what the launcher sets: in full, with =, abbreviated (the entry's parser would take each as the option)
    (["--policy", "/other"], "--policy cannot follow --: the launcher sets it from --checkpoint"),
    (["--policy=/other"], "--policy cannot follow --"),
    (["--pol", "/other"], "--pol after -- is not an option of the engine's entry \\(written in full\\)"),
    (["--drafter", "/other"], "--drafter cannot follow --: the launcher sets it from --drafter"),
    (["--port", "1"], "--port cannot follow --: the launcher sets it from --port"),
    (["--po=1"], "--po=1 after -- is not an option"),
    (["--camera", "a=1x1"], "--camera cannot follow --: the launcher sets it from --cameras"),
    (["--embodiment-id", "other"], "--embodiment-id cannot follow --: the launcher sets it"),
    (["--max-context-tokens", "64"], "--max-context-tokens cannot follow --: the launcher sets it from --context"),
    (["--max-context", "64"], "--max-context after -- is not an option"),
    (["--max-text-tokens=1"], "--max-text-tokens cannot follow --: the launcher sets it from --preset"),
    (["--robots", "8"], "--robots cannot follow --: the launcher sets it from --robots"),
    (["--rob", "8"], "--rob after -- is not an option"),
    (["--text-temperature", "1"], "--text-temperature cannot follow --: the launcher sets it from --preset"),
    (["--text-top-k", "80"], "--text-top-k cannot follow --"),
    (["--action-temperature=1"], "--action-temperature cannot follow --"),
    (["--action-top-k", "1"], "--action-top-k cannot follow --"),
    (["--no-speculate", "--robots", "8"], "--robots cannot follow --"),
    (["--latency-trace", "/t", "--port=1"], "--port cannot follow --"),
    # the engine's own options: in full, with a value the entry can read
    (["--no-spec"], "--no-spec after -- is not an option of the engine's entry \\(written in full\\)"),
    (["--unknown"], "--unknown after -- is not an option"),
    (["--help"], "--help after -- is not an option"),
    (["-h"], "-h after -- is not an option of the engine's entry"),
    (["--print"], "--print after -- is not an option"),
    (["--"], "-- after -- is not an option"),
    (["stray"], "stray after -- is not an option. Its options: --budget-ms, --fleet, --host, --latency-trace"),
    (["--no-speculate", "stray"], "stray after -- is not an option"),
    (["--no-speculate=1"], "--no-speculate after -- takes no value"),
    (["--budget-ms"], "--budget-ms after -- needs a value"),
    (["--budget-ms", "--no-speculate"], "--budget-ms after -- needs a value"),
    (["--budget-ms", "soon"], "--budget-ms after --: 'soon' is not a number"),
    (["--budget-ms="], "--budget-ms after --: '' is not a number"),
    (["--startup-warmup-turns", "1.5"], "--startup-warmup-turns after --: '1.5' is not an integer"),
])  # fmt: skip
def test_what_would_replace_a_checked_value_or_stop_the_entry_is_refused(entry, extra, message):
    with pytest.raises(ValueError, match=message):
        serve.forwarded(extra, entry)
    served = _entry_reads([*BASE, *extra, "--host", "127.0.0.1"])
    if served is not None:  # the entry would have started: with a value that is not the one the launcher checked
        checked = _entry_reads(BASE)
        assert any(served[name] != checked[name] for name in checked if name != "host")


def test_nothing_is_forwarded_to_an_entry_whose_options_cannot_be_read(tmp_path):
    for name, text in (("absent.py", None), ("other.py", "print('no parser here')"), ("broken.py", "def (:")):
        if text is not None:
            (tmp_path / name).write_text(text)
        assert serve.forwarded([], tmp_path / name) == []  # nothing to forward: the entry is not read
        with pytest.raises(ValueError, match=f"the options of .*{name} cannot be read: nothing can follow --"):
            serve.forwarded(["--no-speculate"], tmp_path / name)


def test_the_launchers_options_are_the_pinned_entrys(entry):
    """On a node that is set up: the options the launcher sets and the ones these tests forward are the pinned
    entry's."""
    sources = Path(os.environ.get("FLASHRT_SOURCES") or _PATH.parents[2] / ".cache" / "flashrt")
    pinned = sources / "FlashRT-Nexus" / "examples" / "ora_robot" / "serve.py"
    if not pinned.is_file() or serve.stale_sources(sources):
        pytest.skip("the engine is not installed at the pinned commits here")
    options = serve.engine_options(pinned)
    assert set(serve.OWNED) | {"--host"} <= set(options)
    assert options == serve.engine_options(entry)


def test_the_entrys_options_are_read_as_its_parser_has_them(entry):
    scope = {}
    exec(ENTRY, scope)
    actions = [action for action in scope["parser"]()._actions if action.option_strings != ["-h", "--help"]]
    expected = {action.option_strings[0]: None if action.nargs == 0 else getattr(action.type, "__name__", "str")
                for action in actions}  # fmt: skip
    assert serve.engine_options(entry) == expected
    assert set(serve.OWNED) | {"--host"} <= set(expected)


def test_the_gpu_is_an_index_or_a_uuid():
    assert serve.parse_arguments(["--gpu", "1"])[0].gpu == "1"
    assert serve.parse_arguments(["--gpu", "GPU-0a1b2c3d"])[0].gpu == "GPU-0a1b2c3d"
    assert serve.parse_arguments([])[0].gpu == "0"


def test_options_override_the_preset(models):
    arguments, extra = _arguments(
        ["--cameras", "224x224,224x224,224x224", "--context", "16384", "--robots", "3", "--port", "18400",
         "--drafter", "none", "--", "--no-speculate", "--latency-trace", "trace.jsonl"],
        models,
    )  # fmt: skip
    assert _value(arguments, "--camera") == [f"{key}=224x224" for key in serve.CAMERAS]
    assert _value(arguments, "--max-context-tokens") == ["16384"]
    assert _value(arguments, "--robots") == ["3"]
    assert _value(arguments, "--port") == ["18400"]
    assert "--drafter" not in arguments
    assert extra == ["--no-speculate", "--latency-trace", "trace.jsonl"]


@pytest.mark.parametrize("extra", [[], ["--host", "0.0.0.0"], ["--host=::"], ["--host", "::", "--host=0.0.0.0"]])
def test_print_and_launch_enforce_loopback(models, extra, monkeypatch, capsys):
    library = models / "FlashRT/flash_rt/libflashrt_hybrid_sm90.so"
    library.parent.mkdir(parents=True)
    library.touch()
    (models / "FlashRT-Nexus/flashrt_nexus").mkdir(parents=True)
    engine = models / "FlashRT-Nexus/examples/ora_robot"
    engine.mkdir(parents=True)
    (engine / "targets.py").write_text(
        "from types import SimpleNamespace\n"
        "def target_for(capability): return SimpleNamespace(library='sm90', precisions=('fp8',))\n"
    )
    (engine / "serve.py").write_text(ENTRY)
    monkeypatch.chdir(models)
    monkeypatch.setenv("FLASHRT_SOURCES", str(models))
    monkeypatch.setenv("MODELS_DIR", str(models))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", ["serve.py"])
    cuda = SimpleNamespace(get_device_capability=lambda _: (9, 0))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setitem(sys.modules, "flashrt_ora_targets", None)
    launched = []
    monkeypatch.setattr(serve, "_run_nexus", lambda path: launched.extend(sys.argv[1:]))
    args = ["--", *extra, "--no-speculate"]
    serve.main(["--print", *args])
    assert not launched
    printed = shlex.split(capsys.readouterr().out)
    serve.main(args)
    assert printed == launched
    parser = argparse.ArgumentParser()
    parser.add_argument("--host")
    parser.add_argument("--no-speculate", action="store_true")
    parsed, _ = parser.parse_known_args(launched)
    assert parsed.host == "127.0.0.1"
    assert parsed.no_speculate
    assert _entry_reads(launched)["host"] == "127.0.0.1"
    # what would replace a value the launcher checked: refused by --print and by a launch alike, nothing started
    del launched[:]
    for refused in (["--robots", "8"], ["--pol", "/other"], ["--max-context-tokens=64"], ["--print"]):
        for mode in ([], ["--print"]):
            with pytest.raises(SystemExit, match=f"serve_flashrt: {refused[0].partition('=')[0]} "):
                serve.main([*mode, "--", *extra, *refused])
    assert not launched and not capsys.readouterr().out


def test_nexus_media_imports_only_during_launch(tmp_path):
    entry = tmp_path / "serve.py"
    entry.write_text(
        "from ora.inference.qwen3_5_trt_chat import _load_chat_cfg\n"
        "from ora.inference.streaming.trt_backend import Qwen35AdapterObservationEncoder\n"
        "from ora.inference import checkpoint\n"
        "from ora.inference.streaming import adapters\n"
        "assert _load_chat_cfg is checkpoint._load_chat_cfg\n"
        "assert Qwen35AdapterObservationEncoder is adapters.Qwen35AdapterObservationEncoder\n"
    )
    serve._run_nexus(str(entry))
    assert "ora.inference.qwen3_5_trt_chat" not in sys.modules
    assert "ora.inference.streaming.trt_backend" not in sys.modules


def test_an_engine_from_another_revision_is_refused(tmp_path, monkeypatch):
    """After this repository moves its pins, a node set up before runs the setup again: the engine it has may not
    know an option the launcher now passes."""
    pins = dict(
        line.split("=", 1) for line in (_PATH.parents[2] / "envs/flashrt/sources.env").read_text().splitlines()
        if "_REV=" in line
    )  # fmt: skip
    for name, key in (("FlashRT", "FLASHRT_REV"), ("FlashRT-Nexus", "FLASHRT_NEXUS_REV")):
        (tmp_path / name / ".git").mkdir(parents=True)
        (tmp_path / name / ".git/HEAD").write_text(pins[key] + "\n")
    (tmp_path / "build/sm90").mkdir(parents=True)
    (tmp_path / "build/sm90/.built").write_text(pins["FLASHRT_REV"] + " 13\n")
    (tmp_path / "FlashRT/flash_rt").mkdir()
    (tmp_path / "FlashRT/flash_rt/libflashrt_hybrid_sm90.so").write_text("")
    assert serve.stale_sources(tmp_path, "sm90") is None
    (tmp_path / "build/sm90/.built").write_text("0" * 40 + " 13\n")
    assert "libflashrt_hybrid_sm90.so is at 000000000000" in serve.stale_sources(tmp_path, "sm90")
    assert serve.stale_sources(tmp_path, "sm120") is None  # no such library here: the launcher says it is not built
    # A library without the record of a finished build: the setup removes a library before it builds, so this is a
    # build that did not go through the setup, or a record that was lost. It is not loaded as the pinned one.
    library = tmp_path / "FlashRT/flash_rt/libflashrt_hybrid_sm120.so"
    library.write_text("")
    assert "libflashrt_hybrid_sm120.so has no record of a finished build" in serve.stale_sources(tmp_path, "sm120")
    (tmp_path / "build/sm120").mkdir()
    (tmp_path / "build/sm120/.built").write_text(pins["FLASHRT_REV"] + " 13\n")
    assert serve.stale_sources(tmp_path, "sm120") is None
    (tmp_path / "FlashRT-Nexus/.git/HEAD").write_text("1" * 40 + "\n")
    assert f"FlashRT-Nexus in {tmp_path} is at 111111111111; this checkout pins" in serve.stale_sources(tmp_path)
    (tmp_path / "FlashRT-Nexus/.git/HEAD").write_text("ref: refs/heads/work\n")  # a developer's checkout
    assert serve.stale_sources(tmp_path) is None
    # (FlashRT is still the setup's checkout: its library is compared)
    assert "libflashrt_hybrid_sm90.so is at 000000000000" in serve.stale_sources(tmp_path, "sm90")
    (tmp_path / "FlashRT/.git/HEAD").write_text("ref: refs/heads/kernels\n")  # ... and a developer's FlashRT:
    assert serve.stale_sources(tmp_path, "sm90") is None  # the library is theirs too
    (tmp_path / "FlashRT/.git/HEAD").unlink()
    (tmp_path / "FlashRT/.git").rmdir()
    (tmp_path / "FlashRT/.git").write_text("gitdir: /elsewhere/.git/worktrees/FlashRT\n")  # a worktree
    assert serve.stale_sources(tmp_path, "sm90") is None
    (tmp_path / "FlashRT/.git").unlink()
    (tmp_path / "FlashRT/.git").mkdir()
    (tmp_path / "FlashRT/.git/HEAD").write_text(pins["FLASHRT_REV"] + "\n")
    (tmp_path / "FlashRT-Nexus/.git/HEAD").write_text("1" * 40 + "\n")
    (tmp_path / "FlashRT-Nexus/flashrt_nexus").mkdir()
    monkeypatch.setenv("FLASHRT_SOURCES", str(tmp_path))
    with pytest.raises(SystemExit, match="this checkout pins .* Run scripts/playground_setup.sh"):
        serve.main(["--print"])


def test_missing_checkpoints_name_the_setup(tmp_path, models):
    with pytest.raises(ValueError, match="playground_setup.sh --server-only --flashrt --precision fp8"):
        _arguments([], tmp_path / "empty")
    (models / "dflash2-fp8" / "draft_vocab.safetensors").unlink()
    with pytest.raises(ValueError, match="not a complete drafter checkpoint: draft_vocab.safetensors missing"):
        _arguments([], models)
    (models / "policy-fp8" / "ora_config.json").unlink()
    (models / "policy-fp8" / "tokenizer.json").write_text("")
    with pytest.raises(ValueError, match="not a complete policy checkpoint: ora_config.json, tokenizer.json missing"):
        _arguments([], models)
    with pytest.raises(ValueError, match="no DFlash2 drafter"):
        _arguments(["--drafter", str(models / "nowhere")], models, precisions=("mixed",))
    with pytest.raises(ValueError, match="names 3 cameras"):
        _arguments(["--cameras", "224x224"], models)


def test_given_directories_are_used(models, tmp_path):
    policy, drafter = write(tmp_path / "my-policy", "policy", "fp8"), write(tmp_path / "my-drafter", "drafter", "fp8")
    arguments, _ = _arguments(["--checkpoint", str(policy), "--drafter", str(drafter)], models)
    assert _value(arguments, "--policy") == [str(policy)]
    assert _value(arguments, "--drafter") == [str(drafter)]
    # ... and checked as the installed ones are: a BF16 export is not served
    for option, kind in (("--checkpoint", "policy"), ("--drafter", "drafter")):
        with pytest.raises(ValueError, match="not pre-quantized"):
            _arguments([option, str(write(tmp_path / f"bf16-{kind}", kind, None))], models)


@pytest.mark.parametrize(
    "precision, name, stored, message",
    [
        # what the other engines' setups can leave under these names (they quantize when they load)
        ("fp8", "dflash2-fp8", None, "dflash2-fp8 holds weights that are not pre-quantized"),  # DRAFTER_URI
        ("fp8", "policy-fp8", None, "policy-fp8 holds weights that are not pre-quantized"),  # CHECKPOINT_URI
        ("mixed", "dflash2-nvfp4", None, "dflash2-nvfp4 holds weights that are not pre-quantized"),
        ("fp8", "dflash2-fp8", "nvfp4", "dflash2-fp8 holds nvfp4 weights"),
        ("fp8", "policy-fp8", "nvfp4", "policy-fp8 holds nvfp4 weights"),
        ("mixed", "policy-nvfp4", "fp8", "policy-nvfp4 holds fp8 weights"),
        ("mixed", "dflash2-nvfp4", "fp8", "dflash2-nvfp4 holds fp8 weights"),
    ],
)
def test_weights_of_another_precision_are_refused(models, precision, name, stored, message):
    write(models / name, COMPONENTS[name][0], stored)
    with pytest.raises(ValueError, match=message) as error:
        _arguments(["--precision", precision], models)
    assert "MODELS_DIR=<directory> scripts/playground_setup.sh" in str(error.value)


def test_weights_are_read_not_only_their_label(models):
    weights = models / "dflash2-fp8" / "model.safetensors"
    data = weights.read_bytes()
    weights.write_bytes(data[:-4])  # a copy that stopped early
    with pytest.raises(ValueError, match="model.safetensors is incomplete"):
        _arguments([], models)
    weights.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="is not a safetensors file"):
        _arguments([], models)
    safetensors(weights, {"fc.weight": "BF16"})  # config.json still says fp8
    with pytest.raises(ValueError, match="does not hold fp8 weights although config.json says so"):
        _arguments([], models)
    (models / "policy-fp8" / "config.json").write_text("fp8")
    with pytest.raises(ValueError, match="config.json is not valid JSON"):
        _arguments([], models)


def test_the_pins_are_read_as_the_shell_reads_them(tmp_path, monkeypatch):
    (tmp_path / "envs/flashrt").mkdir(parents=True)
    (tmp_path / "envs/flashrt/sources.env").write_text(
        "# the commits\nFLASHRT_URL=https://example.invalid/FlashRT.git\n"
        'export FLASHRT_REV="' + "a" * 40 + '"  # quoted, exported, with a comment\n'
        "FLASHRT_NEXUS_REV='" + "b" * 40 + "'\n"
    )
    monkeypatch.setattr(serve, "ROOT", tmp_path)
    sources = tmp_path / "sources"
    for name, commit in (("FlashRT", "a" * 40), ("FlashRT-Nexus", "b" * 40)):
        (sources / name / ".git").mkdir(parents=True)
        (sources / name / ".git/HEAD").write_text(commit + "\n")
    assert serve.stale_sources(sources) is None
    (sources / "FlashRT/.git/HEAD").write_text("c" * 40 + "\n")
    assert "FlashRT in" in serve.stale_sources(sources) and "pins aaaaaaaaaaaa" in serve.stale_sources(sources)


def test_exports_without_the_precision_field_are_read_from_their_weights(models, tmp_path):
    """An export that predates ora_precision: its tensors say which pair it is, which is what the engine reads."""
    for name in ("policy-nvfp4", "dflash2-nvfp4", "policy-fp8", "dflash2-fp8"):
        (models / name / "config.json").write_text("{}")
    assert serve.checkpoints.precision_of(models / "policy-nvfp4", "policy") == "mixed"
    assert serve.checkpoints.precision_of(models / "dflash2-fp8", "drafter") == "fp8"
    mixed, _ = _arguments([], models, precisions=("mixed",))
    assert _value(mixed, "--policy") == [str(models / "policy-nvfp4")]
    hopper, _ = _arguments([], models)
    assert _value(hopper, "--drafter") == [str(models / "dflash2-fp8")]
    with pytest.raises(ValueError, match=r"policy-fp8 holds fp8 weights \(model.safetensors\)"):
        _arguments(["--checkpoint", str(models / "policy-fp8")], models, precisions=("mixed",))
    bf16 = write(tmp_path / "export", "policy", None)
    assert serve.checkpoints.precision_of(bf16, "policy") is None
    with pytest.raises(ValueError, match=r"export holds weights that are not pre-quantized \(model.safetensors\)"):
        _arguments(["--checkpoint", str(bf16)], models)


def test_the_label_and_the_weights_have_to_agree(models):
    drafter, policy = models / "dflash2-fp8", models / "policy-nvfp4"
    write(drafter, "drafter", "nvfp4")  # NVFP4 weights ...
    (drafter / "config.json").write_text('{"ora_precision": "fp8"}')  # ... labelled fp8
    with pytest.raises(ValueError, match="dflash2-fp8/model.safetensors does not hold fp8 weights although"):
        _arguments([], models)
    write(policy, "policy", "fp8")
    (policy / "config.json").write_text('{"ora_precision": "nvfp4"}')
    with pytest.raises(ValueError, match="policy-nvfp4/model.safetensors does not hold nvfp4 weights although"):
        _arguments([], models, precisions=("mixed",))


def test_an_fp8_weight_is_stored_with_its_row_scales(models):
    """The format of this repository's FP8 rows (ora/inference/packed_weights.py): a header that has an FP8 weight
    without them is not a release, whatever its label says. The check reads the header; it does not load weights."""
    problem, drafter = serve.checkpoints.problem, models / "dflash2-fp8"
    assert problem(drafter, "drafter", "fp8") is None
    # a BF16 fc beside an FP8 weight that has no scales
    safetensors(drafter / "model.safetensors", {"fc.weight": "BF16", "layers.0.attn.weight": "F8_E4M3"})
    message = problem(drafter, "drafter", "fp8")
    assert "holds an FP8 weight without its row scales (layers.0.attn.weight)" in message
    with pytest.raises(ValueError, match="without its row scales"):
        _arguments(["--precision", "fp8"], models)
    # a scale per row: two rows of four, two scales
    rows = {"fc.weight": "F8_E4M3", "fc.row_scale": "F32"}
    safetensors(drafter / "model.safetensors", rows, {"fc.weight": [2, 4], "fc.row_scale": [2]})
    assert problem(drafter, "drafter", "fp8") is None
    safetensors(drafter / "model.safetensors", rows, {"fc.weight": [2, 4], "fc.row_scale": [1]})
    assert "without its row scales (fc.weight)" in problem(drafter, "drafter", "fp8")
    # the NVFP4 pair's block scales are FP8 tensors that are not weights: left to the engine
    assert problem(models / "policy-nvfp4", "policy", "mixed") is None
    assert problem(models / "dflash2-nvfp4", "drafter", "mixed") is None


def test_what_cannot_be_read_is_said_and_not_raised(models, tmp_path):
    problem = serve.checkpoints.problem
    drafter = models / "dflash2-fp8"
    (drafter / "config.json").write_text("[]")
    assert "config.json is not a JSON object" in problem(drafter, "drafter", "fp8")
    (drafter / "config.json").write_text('{"ora_precision": "fp8"}')
    header = b'{"fc.weight": {"dtype": "F8_E4M3", "shape": [1], "data_offsets": [0, "eight"]}}'
    (drafter / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + bytes(8))
    assert "model.safetensors is not a safetensors file" in problem(drafter, "drafter", "fp8")
    # the earlier combined repository's layout: named, with what to do about it
    legacy = write(tmp_path / "legacy", "policy", None)
    (legacy / "ora_config.json").rename(legacy / "one_model_config.json")
    assert "holds a checkpoint of the earlier combined repository" in problem(legacy, "policy", "fp8")
    assert problem(legacy, "policy", "fp8").endswith(serve.checkpoints.SEPARATE)
    if os.geteuid():  # (root reads everything)
        weights = models / "policy-fp8/model.safetensors"
        weights.chmod(0)
        try:
            assert "policy-fp8 cannot be read (Permission denied)" in problem(models / "policy-fp8", "policy", "fp8")
            with pytest.raises(ValueError, match="cannot be read"):
                _arguments([], models)
        finally:
            weights.chmod(0o644)


def test_policy_files_are_the_release_layout():
    source = ast.parse((_PATH.parents[2] / "scripts" / "playground_models.py").read_text())
    (release,) = [
        ast.literal_eval(node.value)
        for node in source.body
        if isinstance(node, ast.Assign) and node.targets[0].id == "POLICY_FILES"
    ]
    assert set(serve.checkpoints.POLICY_FILES) == {
        *release, "config.json", "model.safetensors", "ora_config.json", "chat_template.jinja"
    }  # fmt: skip
