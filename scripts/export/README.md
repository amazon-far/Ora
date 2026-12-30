# Prepare and serve the released models

`scripts/playground_setup.sh` installs the policy and DFlash2 drafter for the selected precision in `.cache/models`. SGLang reads the released drafter directly.

```bash
scripts/playground_setup.sh --models-only --precision bf16   # policy and dflash2
scripts/playground_setup.sh --models-only --precision fp8    # policy-fp8 and dflash2-fp8
scripts/playground_setup.sh --models-only --precision mixed  # policy-nvfp4 and dflash2-nvfp4 (Blackwell)
```

## SGLang

Start a model host for the real camera preset from the checkout root.

```bash
scripts/playground.sh --setup --engine sglang --preset real --gpus 0 --stations 0 --no-prewarm
```

Use `--preset abc-sim` for simulation. The [SGLang guide](../../serving/sglang/README.md) covers checkpoint selection, optional streaming optimizations and the YAM HTTP bridge.

## FlashRT

[FlashRT](../../serving/flashrt/README.md) serves the released FP8 and NVFP4 pairs as they are on RTX 5090 and RTX PRO 6000 Blackwell (NVFP4 pair), H100 / H200 (FP8 pair, or NVFP4), A100 / A800 and Jetson AGX Thor (NVFP4 pair): no export or engine build. The setup compiles its kernel library for the node's GPU, which needs the CUDA 13 toolkit (`nvcc`).

```bash
scripts/playground_setup.sh --server-only --flashrt   # the card's pair, the environment, the kernel library
serving/flashrt/run.sh --gpu 0                        # add --robots N for N robots on this GPU
```

The server listens on `127.0.0.1:18371` and reports `ORA_NATIVE_READY` after startup. Attach the playground with `--model ws://127.0.0.1:18371`.
