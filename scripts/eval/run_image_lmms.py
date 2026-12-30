"""Serve a checkpoint locally and score Ora's nine LMMS image benchmarks."""

import argparse
import json
import math
import os
import re
import secrets
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from scripts.eval.publish_lmms_result import publish

ROOT = Path(__file__).resolve().parents[2]
TASK_DIR = ROOT / "scripts/eval/lmms-tasks"
LOCAL_PREFIX = Path("/usr/local")
ORA_POLICIES = {"bf16": "policy", "fp8": "policy-fp8", "mixed": "policy-nvfp4"}
TASKS = (
    "erqa",
    "robo_spatial_all_flex",
    "embspatial_flex",
    "blink_flex",
    "cv_bench_flex",
    "realworldqa_flex",
    "mmmu_val",
    "mmbench_en_dev_static",
    "ocrbench",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", action="store_true", help="Install the evaluator, selected runtime and checkpoint.")
    parser.add_argument(
        "--backend",
        choices=("sglang", "vllm"),
        default="sglang",
        help="SGLang serves Ora. vLLM serves the pinned MolmoAct2 model.",
    )
    parser.add_argument("--suite", choices=("image",), default="image", help=argparse.SUPPRESS)
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--checkpoint", type=Path, help="Prepared model directory. Ora uses the export's precision.")
    model.add_argument("--precision", choices=ORA_POLICIES, help="Select a pinned Ora policy (default: bf16).")
    parser.add_argument("--tasks", default=",".join(TASKS), help="Comma-separated image benchmarks or BLINK splits.")
    parser.add_argument("--model-name", help="Model ID advertised by the local OpenAI API.")
    parser.add_argument("--limit", help="Examples per split, or a fraction between zero and one.")
    parser.add_argument("--offset", type=int, default=0, help="Starting example in each split (requires --limit).")
    parser.add_argument(
        "--output-dir", type=Path, help="Empty results directory (default: a new run in outputs/evals)."
    )
    parser.add_argument("--port", type=int, default=8004)
    parser.add_argument("--startup-timeout", type=int, default=900, help="Server readiness timeout in seconds.")
    parser.add_argument("--request-timeout", type=int, default=600, help="Per-question timeout in seconds.")
    parser.add_argument("--tensor-parallel-size", type=int, help="MolmoAct2 vLLM GPU count (default: 2).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.backend == "vllm" and args.precision:
        parser.error("--precision selects an Ora policy and requires --backend sglang")
    requested = args.tasks.split(",")
    allowed = set(TASKS) | {p.stem for p in TASK_DIR.glob("blink_flex_*.yaml")}
    if set(requested) - allowed or len(set(requested)) != len(requested):
        parser.error(f"choose distinct image benchmarks from {', '.join(sorted(allowed))}")
    if "blink_flex" in requested and any(name.startswith("blink_flex_") for name in requested):
        parser.error("choose the BLINK group or its individual splits")
    if args.limit is not None:
        try:
            limit = float(args.limit)
        except ValueError:
            parser.error("invalid --limit")
        if not math.isfinite(limit) or limit <= 0 or (limit >= 1 and not limit.is_integer()):
            parser.error("--limit must be a positive example count or a fraction between zero and one")
    if args.offset < 0 or (args.offset and not args.limit):
        parser.error("--offset must be nonnegative and requires --limit")
    if not 0 < args.port < 65536 or min(args.startup_timeout, args.request_timeout) < 1:
        parser.error("choose a valid port and positive timeouts")
    if args.tensor_parallel_size is not None and (args.backend != "vllm" or args.tensor_parallel_size < 1):
        parser.error("--tensor-parallel-size requires vLLM and a positive GPU count")
    args.model_name = args.model_name or ("molmoact2" if args.backend == "vllm" else "ora-image")
    if not re.fullmatch(r"[\w./-]+", args.model_name):
        parser.error("invalid model name")
    return args


def server_command(args, checkpoint, env, scratch):
    """Use the model's own processor, template and serving runtime."""
    env.update(
        PYTHONPATH=str(ROOT),
        OMP_NUM_THREADS="1",
        MASTER_ADDR="127.0.0.1",
        GLOO_SOCKET_IFNAME="lo",
        NCCL_SOCKET_IFNAME="lo",
        TP_SOCKET_IFNAME="lo",
    )
    if args.backend == "vllm":
        python = ROOT / "scripts/eval/molmoact2_vllm/.venv/bin/python"
        env.update(VLLM_PLUGINS="molmoact2_lmms", VLLM_HOST_IP="127.0.0.1")
        return [
            python,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--model",
            checkpoint,
            "--served-model-name",
            args.model_name,
            "--api-key",
            env["OPENAI_API_KEY"],
            "--trust-remote-code",
            "--dtype",
            "bfloat16",
            "--tensor-parallel-size",
            str(args.tensor_parallel_size or 2),
            "--max-model-len",
            "16384",
            "--max-num-seqs",
            "32",
            "--max-num-batched-tokens",
            "16384",
            "--gpu-memory-utilization",
            "0.65",
            "--seed",
            str(args.seed),
            "--generation-config",
            "vllm",
            "--chat-template-content-format",
            "openai",
            "--limit-mm-per-prompt",
            '{"image":16}',  # The largest ERQA question has 16 images.
            "--enforce-eager",
            "--no-enable-prefix-caching",
            "--no-enable-chunked-prefill",
            "--mm-processor-cache-gb",
            "0",
        ]

    if not any((checkpoint / name).is_file() for name in ("ora_config.json", "one_model_config.json")):
        raise ValueError(f"expected an Ora serving export in {checkpoint}")
    flags = []
    if args.precision:
        flags.extend(["--precision", args.precision])
    python = Path(env.get("SGLANG_PYTHON", ROOT / "envs/sglang/.venv/bin/python"))
    if not env.get("CUDA_HOME"):
        env.pop("CUDA_HOME", None)
        for name in ("cuda-13.4", "cuda-13.0", "cuda"):
            nvcc = LOCAL_PREFIX / name / "bin/nvcc"
            if nvcc.is_file() and os.access(nvcc, os.X_OK):
                env["CUDA_HOME"] = str(LOCAL_PREFIX / name)
                break
    path = [str(python.parent), env["PATH"]]
    if cuda := env.get("CUDA_HOME"):
        path.insert(0, f"{cuda}/bin")
    env.update(
        SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE=(scratch / "store").as_uri(),
        SGLANG_HOST_IP="127.0.0.1",
        HOST_IP="127.0.0.1",
        PATH=os.pathsep.join(path),
    )
    return [
        python,
        ROOT / "scripts/serve_qwen35_chat.py",
        "--backend",
        args.backend,
        "--checkpoint",
        checkpoint,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--model-name",
        args.model_name,
        "--max-input-tokens",
        "16384",
        "--max-context-tokens",
        "16384",
        "--max-new-tokens",
        "4096",
        "--max-request-bytes",
        str(64 << 20),
        "--seed",
        str(args.seed),
        *flags,
    ]


def ready(server, args, api_key):
    if server.poll() is not None:
        raise RuntimeError(f"{args.backend} server exited with status {server.returncode}. See server.log.")
    # Ora identifies the owning PID. vLLM authenticates a fresh per-run API key.
    endpoint = "/v1/models" if args.backend == "vllm" else "/health"
    request = Request(f"http://127.0.0.1:{args.port}{endpoint}", headers={"Authorization": f"Bearer {api_key}"})
    try:
        with urlopen(request, timeout=1) as response:
            data = json.load(response)
    except (URLError, OSError, ValueError):
        return False
    if args.backend == "vllm":
        return any(model["id"] == args.model_name for model in data["data"])
    return data.get("pid") == server.pid and data.get("model") == args.model_name


def stop_process_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            process.poll()
            os.killpg(process.pid, 0)
            time.sleep(0.2)
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def run_checked(cmd, **kwargs):
    process = subprocess.Popen(cmd, start_new_session=True, **kwargs)
    try:
        status = process.wait()
    except BaseException:
        stop_process_group(process)
        raise
    if status:
        stop_process_group(process)
        raise subprocess.CalledProcessError(status, cmd)


def evaluate(args, python, env, output):
    # Ora serializes chat requests. The MolmoAct2 reference uses vLLM's 32 sequence slots.
    concurrency = 32 if args.backend == "vllm" else 1
    model_args = (
        f"model_version={args.model_name},base_url=http://127.0.0.1:{args.port}/v1,timeout={args.request_timeout},"
        f"num_concurrent={concurrency},adaptive_concurrency=False,prefix_aware_queue=False,max_retries=1"
    )
    if args.backend != "vllm":
        model_args += ",enable_thinking_kwarg=False"
    cmd = [
        python,
        "-m",
        "ora_lmms_eval",
        "--model",
        "openai",
        "--model_args",
        model_args,
        "--tasks",
        args.tasks,
        "--include_path",
        TASK_DIR,
        "--batch_size",
        "1",
        "--log_samples",
        "--output_path",
        output,
        "--seed",
        str(args.seed),
        "--offset",
        str(args.offset),
    ]
    if args.limit is not None:
        cmd.extend(["--limit", args.limit])
    with (output / "lmms.log").open("w") as log:
        run_checked(
            cmd,
            env={**env, "CUDA_VISIBLE_DEVICES": "", "LMMS_IMAGE_ENCODE_FORMAT": "PNG"},
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    with (output / "lmms.log").open(errors="replace") as log:
        if any(re.search(r"All \d+ attempts failed|LMMS_EVAL_REQUEST_FAILED", line) for line in log):
            raise RuntimeError("lmms-eval recorded a failed model request. See lmms.log.")


def run(args):
    if args.setup:
        backend_flag = {"vllm": "--molmoact2", "sglang": "--sglang"}[args.backend]
        setup = ["bash", ROOT / "scripts/playground_setup.sh", "--lmms", backend_flag]
        if args.checkpoint:
            setup.append("--skip-models")
        elif args.precision:
            setup.extend(["--precision", args.precision])
        run_checked(setup)
    models = Path(os.getenv("MODELS_DIR", ROOT / ".cache/models"))
    policy = "molmoact2" if args.backend == "vllm" else ORA_POLICIES[args.precision or "bf16"]
    checkpoint = (args.checkpoint or models / policy).resolve(strict=True)
    evaluator = ROOT / "envs/lmms-eval/.venv/bin/python"
    if not evaluator.is_file():
        raise FileNotFoundError("Install envs/lmms-eval with scripts/playground_setup.sh --lmms.")
    if args.output_dir:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=True)
    else:
        base = ROOT / "outputs/evals"
        base.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=f"{args.backend}-image-", dir=base))
    # Keep prior and concurrent outputs intact. O_EXCL also arbitrates simultaneous launches.
    if any(output.iterdir()):
        raise ValueError(f"use a fresh output directory; {output} already contains files")
    with socket.socket() as probe:
        # Match the server's bind behavior when connections from a previous run are in TIME_WAIT.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", args.port))
    with (output / "server.log").open("x") as log, tempfile.TemporaryDirectory(prefix="ora-lmms-") as tmp:
        scratch = Path(tmp)
        env = {**os.environ, "PYTHON_DOTENV_DISABLED": "1", "OPENAI_API_KEY": secrets.token_hex(16)}
        # Native distributed workers open sockets independently of the API server's --host.
        env["LD_PRELOAD"] = subprocess.check_output(
            ["bash", "-ec", 'source serving/loopback.sh; enable_loopback; printf "%s" "$LD_PRELOAD"'],
            cwd=ROOT,
            text=True,
        )
        # The pinned lmms-eval tracker can log HF_TOKEN. The Hub also reads credentials from a private file.
        token = env.pop("HF_TOKEN", None)
        legacy = env.pop("HUGGING_FACE_HUB_TOKEN", None)
        if token and legacy and token != legacy:
            raise ValueError("HF_TOKEN and HUGGING_FACE_HUB_TOKEN differ")
        if token or legacy:
            token_file = scratch / "token"
            token_file.write_text(token or legacy)
            token_file.chmod(0o600)
            env["HF_TOKEN_PATH"] = str(token_file)
        server_env = env.copy()
        cmd = server_command(args, checkpoint, server_env, scratch)
        print(f"Starting {args.backend} with {checkpoint}\nResults and logs in {output}", flush=True)
        # vLLM's CPU feature probe can leave a core file on restricted hosts.
        server = subprocess.Popen(
            cmd,
            cwd=scratch if args.backend == "vllm" else ROOT,
            env=server_env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + args.startup_timeout
            while not ready(server, args, env["OPENAI_API_KEY"]):
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"server readiness timed out. See {output / 'server.log'}.")
                time.sleep(1)
            print(f"Scoring {args.tasks}. Follow {output / 'lmms.log'} for progress.", flush=True)
            evaluate(args, evaluator, env, output)
            if not ready(server, args, env["OPENAI_API_KEY"]):
                raise RuntimeError("the launched model server is no longer available")
            # MMBench also writes submissions/mmbench_en_dev_static_results.json.
            (results,) = (path for path in output.glob("*/*_results.json") if path.parent.name != "submissions")
            result = publish(
                results_file=results,
                output_dir=output,
                backend=args.backend,
                checkpoint=checkpoint,
                model_name=args.model_name,
                tasks=args.tasks,
                server_log=output / "server.log",
                lmms_log=output / "lmms.log",
                allow_partial=args.limit is not None,
            )
            print(f"Scored results in {result}", flush=True)
        finally:
            stop_process_group(server)


if __name__ == "__main__":

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    run(parse_args())
