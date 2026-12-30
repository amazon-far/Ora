# SGLang streaming server

One SGLang engine serves multiple robot sessions on a GPU. Each session has its own recurrent state and attention history. The server accepts the playground’s MsgPack WebSocket protocol on `--port`. Optional `--yam-ports` starts an HTTP bridge per robot. Each bridge implements `GET /health`, `POST /reset` and `POST /act`, converts observations to policy inputs and returns five 14-joint targets at 30 Hz. The bridges communicate with the engine over a Unix socket.

## Run from source

From the checkout root, install the pinned SGLang environment, policy and drafter, then start the model host. Choose the preset and precision that the stations will use. [Playground quickstart](../../docs/playground-quickstart.md)

```bash
scripts/playground.sh --setup --preset real --engine sglang --precision fp8 \
  --gpus 0 --stations 0 --no-prewarm
```

For standalone serving with the optional YAM HTTP ports, run the command below from the checkout root. It loads the released FP8 policy. Set `SGLANG_PYTHON` to use another compatible installation.

```bash
scripts/playground_setup.sh --server-only --sglang --precision fp8
serving/sglang/run.sh .cache/models/policy-fp8 0 18060 \
  --dflash .cache/models/dflash2-fp8 --max-context-tokens 65536 \
  --yam-ports 8202-8207
```

Once the server is ready, check the first bridge from a second terminal on the same host.

```bash
curl --fail http://127.0.0.1:8202/health
```

The launcher binds to `127.0.0.1` and uses a file rendezvous for torch.distributed. `--max-clients` caps concurrent requests. `--dflash DIR` points directly to a released DFlash2 checkpoint. Omit it for target-only decoding. Both checkpoints supply their own precision metadata. See the [native environment](../../envs/sglang/README.md) for the upstream pin and CPU tests.

## Optional streaming optimizations

Use `--speculation text-only` with a DFlash2 checkpoint to keep drafting for reasoning and chat while decoding actions on the target model. The first committed token selects the path. The default is `all` with a drafter and `none` without one.

With CUDA graphs enabled, text-only mode captures a dedicated action graph for one target position per request. Text retains its DFlash verification graph. Unsupported batches and graph-disabled runs use eager action decode.

Use `--action-tail combined` with a five-code action schedule, with or without a drafter. The action decoder processes the codes while the engine consumes the last code and both closing tokens in one state update. WebSocket clients can receive the chunk before that update finishes. The next turn waits for completion. The Unix socket used by YAM buffers all events until the turn finishes. The default is `legacy`.

Both options use one GPU per engine with tensor, data and pipeline parallel sizes of one. Keep Ora's defaults for overlap scheduling and mixed chunking (both off), streaming sessions and custom logit processing (both on).

For example, on a B200 with the released NVFP4 checkpoints, enable both options together.

```bash
serving/sglang/run.sh .cache/models/policy-nvfp4 0 18060 \
  --dflash .cache/models/dflash2-nvfp4 --speculation text-only --action-tail combined
```

With `scripts/playground.sh`, pass the two options after the final `--`. Either optimization uses a process-private copy of the pinned SGLang installation, verified and patched at startup using Git. To return to stock behavior, restart without the options. The five-token engine replay bypasses these streaming features.

## Historical H200 measurements

The following legacy server p50 latencies include HTTP, image decoding and inverse kinematics at 16k context with an FP8 policy. Five steps at 30 Hz give an action chunk a 166.7 ms budget.

| Robots per H200 | Plain decode | DFlash2 |
|---|---:|---:|
| 1 | 126 ms | 165 ms |
| 2 | 163 ms | 205 ms |
| 3 | 190 ms | |
| 4 | 224 ms | |
| 6 | 290 ms | 344 ms |

On the measured real episodes, the drafter accepted an average of 6.07 tokens and reduced median reasoning latency from 589 to 254 ms. Drafting on action turns added about 36–40 ms. Each observation comprised about 1.1k tokens. Prefill for the 24 recurrent layers took about 50–60 ms per step. An earlier implementation used an extra prefill request of about 85 ms and up to 24 ms per step for mask processing. The streaming server commits eviction on the action request and applies per-row sampling on the GPU.

## Check session isolation

Start the WebSocket server with `--deterministic`. This client compares each robot's transcript when running alone and concurrently. Use a Python environment with NumPy, Pillow, MsgPack and WebSockets installed.

```bash
PYTHONPATH="$PWD:$PWD/serving/sglang" envs/sglang/.venv/bin/python \
  serving/sglang/scripts/isolation_test.py ws://127.0.0.1:18060 --clients 4
```

## Six-client B200 action replay

Use a dedicated B200 and an NPZ containing six chronological clips, each with two warm-up frames and 16 measured frames. Store uint8 RGB arrays named `base_0_rgb` (540 × 960), `left_wrist_0_rgb` and `right_wrist_0_rgb` (both 360 × 640) with shape (6, 18, height, width, 3). Include `state` with shape (6, 18, 20). Prepare the JPEG quality 85 round trip before packing the arrays.

```bash
serving/sglang/run.sh .cache/models/policy-nvfp4 0 18400 --max-clients 6 --max-context-tokens 131072 \
  --probes "$PROBES" --benchmark-actions "$RESULTS/plain.json"
serving/sglang/run.sh .cache/models/policy-nvfp4 0 18400 --max-clients 6 --max-context-tokens 131072 \
  --probes "$PROBES" --benchmark-actions "$RESULTS/dflash.json" --dflash .cache/models/dflash2-nvfp4
```

The [upstream cookbook](https://github.com/sgl-project/sglang/blob/acdd459769ff56efdf663836657d6b1c4ed5b80d/docs/cookbook/autoregressive/Amazon/Ora.mdx) uses five generated tokens, eviction to zero and no delay between steps. A five-token limit still permits reasoning replies. This replay uses SGLang's logit processor to restrict greedy decoding to the checkpoint's FSQ vocabulary on every step, including warmup. The cookbook does not specify its routing method. Simulation keeps normal reasoning and action routing.

Timing includes the action mask and engine response delivery. It excludes image preparation, networking and FSQ decoding. Check the recorded prompt lengths, action token range (exclusive upper bound) and observation provenance when comparing measurements.

Replay forces `SGLANG_VLM_CACHE_SIZE_MB=0` before SGLang starts so repeated frames still require vision encoding. The report records this capacity as `vlm_cache_size_mb`. A non-action response or nonzero KV cache hit count (`max_cached_tokens`) fails the run, including during warmup.
