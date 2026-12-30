"""FlashRT model server: Ora as FlashRT's native program for the card, behind this repository's streaming server.

    serving/flashrt/run.sh --gpu 0                       # the card's checkpoints, the real preset
    serving/flashrt/run.sh --gpu 0 --preset abc-sim      # the simulator's cameras and decode options
    serving/flashrt/run.sh --gpu 0 --robots 3            # three robots on this GPU

This file is the Ora side of the engine and holds none of it. It reads the preset (cameras, decode options, serving
context), picks the checkpoints the card is served with, and calls the server entry of the FlashRT-Nexus checkout
that ``envs/flashrt/install.sh`` pinned: the backend behind ``ora.inference.streaming`` (sessions, the several-robot
scheduler, the table of cards) lives there, the kernels in FlashRT. See README.md in this directory.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import os
import re
import runpy
import shlex
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
# the check of a model directory, next to this file (loaded by its path: the launcher runs as a script)
_SPECIFICATION = importlib.util.spec_from_file_location(
    "flashrt_checkpoints", Path(__file__).with_name("checkpoints.py")
)
checkpoints = importlib.util.module_from_spec(_SPECIFICATION)
_SPECIFICATION.loader.exec_module(checkpoints)
EMBODIMENT = "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"
CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
MODEL_DIRECTORY = {"fp8": "fp8", "mixed": "nvfp4"}  # --precision -> the suffix of .cache/models/policy-* / dflash2-*
SETUP = "Run scripts/playground_setup.sh --server-only --flashrt on this node."
# The options of the engine's entry that the launcher gives from its own options and the preset, each with where it
# is set. The entry reads the last value of an option, so one of these after ``--`` would replace a checked value.
OWNED = {
    "--policy": "--checkpoint",
    "--drafter": "--drafter",
    "--port": "--port",
    "--camera": "--cameras",
    "--robots": "--robots",
    "--max-context-tokens": "--context",
    "--max-text-tokens": "--preset",
    "--text-temperature": "--preset",
    "--text-top-k": "--preset",
    "--action-temperature": "--preset",
    "--action-top-k": "--preset",
    "--embodiment-id": None,  # the embodiment of the released policies
}


def parse_arguments(argv: list[str] | None) -> tuple[argparse.Namespace, list[str]]:
    """Split the launcher's options from the ones that go to the engine's own entry (after ``--``)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:
        split = argv.index("--")
        argv, extra = argv[:split], argv[split + 1 :]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu", default="0", help="the GPU (index or UUID); its architecture selects the program")
    parser.add_argument("--port", type=int, default=18371, help="loopback only; reach it through an SSH forward")
    parser.add_argument(
        "--preset", default="real", help="cameras, decode options and context: ora/playground/presets.py"
    )
    parser.add_argument(
        "--cameras", default=None, help="HxW,HxW,HxW (top, left wrist, right wrist; default the preset's)"
    )
    parser.add_argument("--precision", choices=sorted(MODEL_DIRECTORY), default=None, help="default: the card's")
    parser.add_argument("--checkpoint", type=Path, default=None, help="a policy directory instead of .cache/models")
    parser.add_argument("--drafter", default=None, help="a DFlash2 drafter directory, or none")
    parser.add_argument("--context", type=int, default=None, help="tokens an episode may keep (default the preset's)")
    parser.add_argument("--robots", type=int, default=1, help="robots that share this model")
    parser.add_argument("--print", action="store_true", help="show the engine's arguments, do not start it")
    return parser.parse_args(argv), extra


def engine_arguments(
    options: argparse.Namespace,
    *,
    precisions: tuple[str, ...],
    preset: dict[str, Any],
    models: Path,
) -> list[str]:
    """The arguments of the engine's server entry for these options on a card served with ``precisions``.

    ``preset`` is one entry of ``ora.playground.presets.PRESETS``; ``models`` is the directory the setup installs the
    pinned checkpoints into. Raises ``ValueError`` when the card is not served with the asked precision, or a model
    directory is missing or does not hold the pre-quantized pair of that precision (``checkpoints.problem``).
    """
    precision = options.precision
    if precision is None:
        precision = precisions[0]
        if options.checkpoint is not None:  # a given policy says which pair it is, when the card serves that pair
            try:
                held = checkpoints.precision_of(options.checkpoint, "policy")
            except (OSError, ValueError, AttributeError):
                held = None  # checkpoints.problem below says what is wrong with the directory
            if held in precisions:
                precision = held
    if precision not in precisions:
        raise ValueError(f"this GPU is served with --precision {' or '.join(precisions)} (got {precision})")
    cameras = (options.cameras.split(",") if options.cameras else None) or list(preset["camera_shapes"])
    if len(cameras) != len(CAMERAS):
        raise ValueError(f"--cameras names {len(CAMERAS)} cameras as HxW,HxW,HxW")
    if not 0 < options.port < 65536:
        raise ValueError(f"--port {options.port} is not a TCP port")
    if options.robots < 1:
        raise ValueError(f"--robots {options.robots}: at least one robot")
    text_cap = preset["serving"]["max_text_tokens"]
    context = preset["serving"]["context"] if options.context is None else options.context
    if context <= text_cap:
        raise ValueError(
            f"--context {context}: an episode needs more than the {text_cap} tokens one reasoning turn may take "
            f"(max_text_tokens of the preset)"
        )
    suffix = MODEL_DIRECTORY[precision]
    checkpoint = options.checkpoint or models / f"policy-{suffix}"
    if not checkpoint.is_dir():
        raise ValueError(
            f"no policy in {checkpoint}: give --checkpoint DIR or install it "
            f"(scripts/playground_setup.sh --server-only --flashrt --precision {precision})"
        )
    # a directory of the models cache: the cache may be another engine's; a given directory: give another one
    others = [other for other in precisions if other != precision]
    given = f"Give a directory of the {precision} pair" + (f", or --precision {others[0]}." if others else ".")
    if issue := checkpoints.problem(checkpoint, "policy", precision, *([given] if options.checkpoint else [])):
        raise ValueError(issue)
    arguments = ["--policy", str(checkpoint.resolve()), "--port", str(options.port)]
    arguments += ["--embodiment-id", EMBODIMENT]
    for key, shape in zip(CAMERAS, cameras, strict=True):
        arguments += ["--camera", f"{key}={shape}"]
    decode = preset["decode"]
    arguments += ["--text-temperature", str(decode["text_temperature"]), "--text-top-k", str(decode["text_top_k"])]
    arguments += ["--action-temperature", str(decode["action_temperature"])]
    arguments += ["--action-top-k", str(decode["action_top_k"])]
    arguments += ["--max-context-tokens", str(context), "--max-text-tokens", str(text_cap)]
    arguments += ["--robots", str(options.robots)]
    if options.drafter != "none":
        drafter = Path(options.drafter) if options.drafter else models / f"dflash2-{suffix}"
        if not drafter.is_dir():
            raise ValueError(f"no DFlash2 drafter in {drafter}: give --drafter DIR (or none) or install it")
        if issue := checkpoints.problem(drafter, "drafter", precision, *([given] if options.drafter else [])):
            raise ValueError(issue)
        arguments += ["--drafter", str(drafter.resolve())]
    return arguments


def engine_options(entry: Path) -> dict[str, str | None]:
    """The options of the engine's server entry, from its source: name -> the type of its value (``None``: a switch).

    The entry builds its parser where it starts the server, so the ``add_argument`` calls are read and nothing is
    run. ``ValueError`` when none can be read."""
    options: dict[str, str | None] = {}
    try:
        source = ast.parse(entry.read_text())
    except (OSError, SyntaxError):
        source = ast.Module(body=[], type_ignores=[])
    for node in ast.walk(source):
        call = isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        if not (call and node.func.attr == "add_argument"):
            continue
        keywords = {keyword.arg: keyword.value for keyword in node.keywords}
        action, kind = keywords.get("action"), keywords.get("type")
        switch = isinstance(action, ast.Constant) and action.value in ("store_true", "store_false")
        for name in node.args:
            if isinstance(name, ast.Constant) and isinstance(name.value, str) and name.value.startswith("--"):
                options[name.value] = None if switch else kind.id if isinstance(kind, ast.Name) else "str"
    if not options:
        raise ValueError(f"the options of {entry} cannot be read: nothing can follow --")
    return options


def forwarded(extra: list[str], entry: Path) -> list[str]:
    """``extra`` (what follows ``--``) when the engine's ``entry`` reads it as it is written; ``ValueError`` if not.

    The entry's parser takes an abbreviation of an option, ``--option=value``, and the last value of an option given
    twice. So that what the launcher checked is what is served, every option here is one of the entry's written in
    full, with a value of its type, and not one the launcher sets (``OWNED``). ``--host`` may be given: the launcher
    puts the loopback address after it."""
    if not extra:
        return []
    options = engine_options(entry)
    free = ", ".join(sorted(set(options) - set(OWNED)))
    numbers = {"int": (int, "an integer"), "float": (float, "a number")}
    position = 0
    while position < len(extra):
        token = extra[position]
        name, attached, value = token.partition("=")
        if name in OWNED and name in options:
            where = f"the launcher sets it from {OWNED[name]}" if OWNED[name] else "the launcher sets it"
            raise ValueError(f"{name} cannot follow --: {where}")
        if name not in options:
            what = "an option of the engine's entry (written in full)" if token.startswith("-") else "an option"
            raise ValueError(f"{token} after -- is not {what}. Its options: {free}")
        kind = options[name]
        if kind is None and attached:
            raise ValueError(f"{name} after -- takes no value (got {token})")
        if kind is not None and not attached:
            position += 1
            value = extra[position] if position < len(extra) else "-"
            if value.startswith("-") and not re.fullmatch(r"-\d+|-\d*\.\d+", value):  # (as the entry's parser reads it)
                raise ValueError(f"{name} after -- needs a value")
        if kind in numbers:
            try:
                numbers[kind][0](value)
            except ValueError:
                raise ValueError(f"{name} after --: {value!r} is not {numbers[kind][1]}") from None
        position += 1
    return list(extra)


def stale_sources(sources: Path, library: str | None = None) -> str | None:
    """What of the engine in ``sources`` is not at the commits ``envs/flashrt/sources.env`` pins: a checkout the
    setup left at another commit, or a kernel ``library`` that the setup did not build from the pinned one (its
    record says another commit, or there is none: the setup removes a library before it builds and records a build
    that finished). ``None`` when nothing is.

    The setup checks out detached. A checkout on a branch (or a worktree) is a developer's: it is not compared, and
    neither is the library of a FlashRT checkout that is one."""
    pins = {}
    for line in (ROOT / "envs/flashrt/sources.env").read_text().splitlines():
        key, assigned, value = line.strip().removeprefix("export ").partition("=")
        if assigned and key.endswith("_REV"):
            pins[key] = value.split("#")[0].strip().strip("'\"")
    developer = False
    for name, key in (("FlashRT", "FLASHRT_REV"), ("FlashRT-Nexus", "FLASHRT_NEXUS_REV")):
        head = sources / name / ".git" / "HEAD"
        commit = head.read_text().strip() if head.is_file() else "ref:"
        if commit.startswith("ref:"):
            developer = developer or name == "FlashRT"
        elif commit != pins[key]:
            return f"{name} in {sources} is at {commit[:12]}; this checkout pins {pins[key][:12]}"
    if library is None or developer:
        return None
    if not (sources / "FlashRT" / "flash_rt" / f"libflashrt_hybrid_{library}.so").is_file():
        return None  # (the launcher says that it is not built)
    built = sources / "build" / library / ".built"  # "<commit> <CUDA release>", written by envs/flashrt/install.sh
    record = built.read_text().split() if built.is_file() else []
    if record[:1] != [pins["FLASHRT_REV"]]:
        state = f"is at {record[0][:12]}" if record else "has no record of a finished build"
        return f"libflashrt_hybrid_{library}.so {state}; this checkout pins {pins['FLASHRT_REV'][:12]}"
    return None


def _run_nexus(entry: str) -> None:
    """Nexus e3a79cf9 imports two shared helpers by their old names in media.OraHost."""
    from ora.inference import checkpoint
    from ora.inference.streaming import adapters

    # Keep the aliases local to this launch, including lazy media initialization.
    aliases = {
        "ora.inference.qwen3_5_trt_chat": checkpoint,
        "ora.inference.streaming.trt_backend": adapters,
    }
    added = {name: module for name, module in aliases.items() if name not in sys.modules}
    sys.modules.update(added)
    try:
        runpy.run_path(entry, run_name="__main__")
    finally:
        for name in added:
            sys.modules.pop(name, None)


def main(argv: list[str] | None = None) -> None:
    options, extra = parse_arguments(argv)
    sources = Path(os.environ.get("FLASHRT_SOURCES") or ROOT / ".cache" / "flashrt").resolve()
    if not (sources / "FlashRT" / "flash_rt").is_dir() or not (sources / "FlashRT-Nexus" / "flashrt_nexus").is_dir():
        raise SystemExit(f"serve_flashrt: FlashRT sources not found in {sources}. {SETUP}")
    if issue := stale_sources(sources):
        raise SystemExit(f"serve_flashrt: {issue} (envs/flashrt/sources.env). {SETUP}")
    engine = sources / "FlashRT-Nexus" / "examples" / "ora_robot"  # the backend behind the streaming server
    os.environ["CUDA_VISIBLE_DEVICES"] = str(options.gpu)  # before torch: one GPU per server
    sys.path[:0] = [str(ROOT), str(sources / "FlashRT")]

    import torch

    from ora.playground.presets import PRESETS

    # the cards FlashRT serves Ora on (a module of the checkout, loaded by its path: no package name to clash)
    specification = importlib.util.spec_from_file_location("flashrt_ora_targets", engine / "targets.py")
    targets = sys.modules[specification.name] = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(targets)

    if options.preset not in PRESETS:
        raise SystemExit(f"serve_flashrt: unknown --preset {options.preset} (one of {', '.join(PRESETS)})")
    try:
        target = targets.target_for(torch.cuda.get_device_capability(0))
    except RuntimeError as error:
        raise SystemExit(f"serve_flashrt: GPU {options.gpu}: {error}") from error
    library = sources / "FlashRT" / "flash_rt" / f"libflashrt_hybrid_{target.library}.so"
    if not library.is_file():
        raise SystemExit(f"serve_flashrt: {library.name} is not built for this node's GPU. {SETUP}")
    if issue := stale_sources(sources, target.library):
        raise SystemExit(f"serve_flashrt: {issue} (envs/flashrt/sources.env). {SETUP}")
    models = Path(os.environ.get("MODELS_DIR") or ROOT / ".cache" / "models")
    try:
        arguments = engine_arguments(
            options, precisions=tuple(target.precisions), preset=PRESETS[options.preset], models=models
        )
        arguments += forwarded(extra, engine / "serve.py")
    except ValueError as error:
        raise SystemExit(f"serve_flashrt: {error}") from error
    arguments += ["--host", "127.0.0.1"]  # the entry reads the last value: whatever was forwarded, loopback
    if options.print:
        print(shlex.join(arguments))
        return

    os.chdir(ROOT)  # resolve user-supplied paths in the caller's directory before entering the Ora checkout
    sys.argv = [str(engine / "serve.py"), *arguments]
    _run_nexus(sys.argv[0])


if __name__ == "__main__":
    main()
