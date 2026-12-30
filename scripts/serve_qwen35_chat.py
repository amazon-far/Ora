"""Serve Ora text and PNG images through the OpenAI-compatible chat API on SGLang."""

from __future__ import annotations

import argparse
import logging
import os
import random
from pathlib import Path

from ora.inference.chat_video_sampling import DEFAULT_MAX_DECODED_BYTES


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("sglang",), default="sglang")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Prepared Ora policy directory.")
    parser.add_argument("--precision", choices=("bf16", "fp8", "mixed"), help="Defaults to the checkpoint's precision.")
    parser.add_argument("--model-name", default="qwen3.5")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--seed", type=int, help="Optional evaluation seed.")
    parser.add_argument("--root-path", default="")
    parser.add_argument("--max-request-bytes", type=int, default=16 * 1024**2)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument(
        "--max-input-tokens", type=int, default=65_536, help="Maximum physical prefix length, including evicted tokens."
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=16_384,
        help="Resident K/V capacity on SGLang, including the reply. Defaults to 16384.",
    )
    parser.add_argument(
        "--max-decoded-bytes", type=int, default=DEFAULT_MAX_DECODED_BYTES, help="Decoded images per request (bytes)."
    )
    args = parser.parse_args(argv)
    if args.max_context_tokens <= args.max_new_tokens:
        parser.error("--max-context-tokens must exceed --max-new-tokens to fit the prefix")
    if not 0 < args.port < 65_536:
        parser.error("--port must be in [1, 65535]")
    for field in ("max_request_bytes", "max_new_tokens", "max_input_tokens", "max_decoded_bytes"):
        if getattr(args, field) <= 0:
            parser.error(f"--{field.replace('_', '-')} must be positive")
    return args


def load_engine(args: argparse.Namespace):
    import torch

    torch.set_num_threads(1)
    if args.seed is not None:
        import numpy as np

        os.environ["PYTHONHASHSEED"] = str(args.seed % 2**32)
        random.seed(args.seed)
        np.random.seed(args.seed % 2**32)
        torch.manual_seed(args.seed)
    from ora.inference.qwen3_5_sglang_chat import SglangImageChat

    return SglangImageChat(
        args.checkpoint,
        device=args.device,
        max_input_tokens=args.max_input_tokens,
        max_context_tokens=args.max_context_tokens,
        seed=args.seed,
        precision=args.precision,
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    engine = load_engine(args)

    from ora.inference.qwen3_5_chat_server import ChatServerCfg, create_app

    cfg = ChatServerCfg(
        model_name=args.model_name,
        root_path=args.root_path,
        max_request_bytes=args.max_request_bytes,
        max_new_tokens=args.max_new_tokens,
        max_input_tokens=args.max_input_tokens,
        max_decoded_bytes=args.max_decoded_bytes,
    )
    app = create_app(engine, cfg)
    engine.serve(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
