"""Run the released Ora checkpoint with plain PyTorch on CUDA, XPU or CPU.

Example:
    python scripts/run_native_policy.py --checkpoint .cache/models/policy --device xpu \
        --image docs/media/figure-1-top-left-three-cubes.jpg --prompt "pick up cube 2"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ora.inference.native import NativeOraPolicy

DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="BF16 Ora policy directory.")
    parser.add_argument("--device", default="auto", help="auto, cuda, xpu, xpu:N or cpu.")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="bf16")
    parser.add_argument(
        "--image", type=Path, action="append", required=True, help="One camera frame, or one per camera."
    )
    parser.add_argument("--size", default="300x400", help="HEIGHTxWIDTH every frame is resized to.")
    parser.add_argument("--prompt", default="pick up the objects and put them in the bin")
    parser.add_argument("--mode", choices=("act", "chat"), default="act")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--output", type=Path, help="Write the result as JSON.")
    args = parser.parse_args(argv)

    height, width = (int(part) for part in args.size.lower().split("x"))
    policy = NativeOraPolicy(args.checkpoint, device=args.device, dtype=DTYPES[args.dtype])
    print(f"device={policy.device} dtype={args.dtype} missing={policy.loading_info.get('missing_keys')}", flush=True)
    frames = [np.asarray(Image.open(path).convert("RGB").resize((width, height))) for path in args.image]
    frames = (frames * len(policy.camera_keys))[: len(policy.camera_keys)] if len(frames) == 1 else frames
    obs = policy.build_observation(frames, policy.plausible_state(), args.prompt)
    if args.mode == "chat":
        reply = policy.chat(obs, max_new_tokens=args.max_new_tokens)
        print(reply)
        result = {"mode": "chat", "device": str(policy.device), "reply": reply}
    else:
        action = policy.act(obs)
        print(f"prompt_tokens={action.prompt_tokens} action_tokens={action.token_ids}")
        print(np.array2string(action.actions, precision=4, suppress_small=True))
        result = {
            "mode": "act",
            "device": str(policy.device),
            "token_ids": action.token_ids,
            "actions": action.actions.tolist(),
        }
    if args.output:
        args.output.write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
