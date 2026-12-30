# FlashRT

[FlashRT](https://github.com/flashrt-project/FlashRT) runs Ora as a native program. It uses CUDA graphs for vision, decoding, action sampling, FSQ and DFlash2. The server shares Ora’s streaming protocol with SGLang, so the same stations, playground and suite clients work with either engine. One GPU can serve several robots. See [Measurements](#measurements) for the tested configurations.

## Quick start

```bash
# once per node (needs nvcc of a CUDA 13 toolkit): the card's checkpoints, the environment, the kernel library
scripts/playground_setup.sh --flashrt

# the playground: one FlashRT server on GPU 0 for two sim stations
scripts/playground.sh --engine flashrt --gpus 0 --stations 2 --station-gpus 0

# or the model server alone (its setup: scripts/playground_setup.sh --server-only --flashrt)
serving/flashrt/run.sh --gpu 0                # one robot, ws://127.0.0.1:18371
serving/flashrt/run.sh --gpu 0 --robots 3     # three robots on the card
```

What is where:

| | |
|---|---|
| `serving/flashrt/serve.py` | the server entry of this repository: reads the preset, picks the checkpoints the card is served with, starts the engine's server. No engine code |
| `serving/flashrt/run.sh` | runs it in the engine's environment |
| `envs/flashrt/` | the environment (`pyproject.toml`, `uv.lock`), the two commits to check out (`sources.env`) and `install.sh`, which checks them out and compiles the kernel library |
| [FlashRT-Nexus](https://github.com/LiangSu8899/FlashRT-Nexus) `examples/ora_robot` | the backend behind the streaming server: it implements this repository's `StreamingBackend` (sessions, the several-robot scheduler, the table of cards) |
| [FlashRT](https://github.com/flashrt-project/FlashRT) | the program and its kernels |

A faster kernel arrives by moving a commit in `envs/flashrt/sources.env`; a new card also needs its row in the
setup's table of cards and pairs (`scripts/playground_setup.sh`).

## Cards and checkpoints

| GPU | Architecture | Checkpoints (`--precision`) | Kernel library |
|---|---|---|---|
| RTX 5090, RTX PRO 6000 Blackwell | SM 12.0 | `mixed`: `policy-nvfp4` + `dflash2-nvfp4` | `sm120` |
| Jetson AGX Thor | SM 11.0 | `mixed`: `policy-nvfp4` + `dflash2-nvfp4` | `sm110` |
| H100, H200 | SM 9.0 | `fp8` (default): `policy-fp8` + `dflash2-fp8`; `mixed` | `sm90` |
| A100, A800 | SM 8.0 | `mixed`: `policy-nvfp4` + `dflash2-nvfp4` | `sm80` |

The table is FlashRT-Nexus's `examples/ora_robot/targets.py`; the launcher picks the row of the GPU it is given and
refuses a card or a checkpoint pair outside it. The BF16 checkpoint is not served by this engine. The other RTX 50
cards are SM 12.0 as well, but with 16 GB or less they are below what the server allocates
([Memory and startup](#memory-and-startup)) and were not run.

FlashRT reads the pre-quantized pairs and does not quantize when it loads. SGLang can also use BF16 weights
under these directory names. For example, a setup with `CHECKPOINT_URI` or `DRAFTER_URI`, or from the
earlier combined repository, leaves BF16 in `policy-fp8` / `dflash2-fp8`. So a directory's name does not say what it
holds, and the setup (before it reuses a cache, and after it installs) and the launcher (before the engine starts)
read it: `ora_precision` in `config.json` (an export from before that field: the tensors themselves), the header of
the weights, the files of a complete checkpoint (`serving/flashrt/checkpoints.py`). Weights of another precision, an
incomplete copy or a missing file stop them with the reason; `--checkpoint` and `--drafter` directories are read the
same way. The check says which release a directory is and that it is whole: the files, the size its header declares,
every FP8 weight with its row scales. It reads the header and does not load the weights, so a checkpoint edited by
hand beyond that is found by the engine when it loads.

SGLang can use a local `policy/` or `dflash2/` when the precision-specific weights are absent.
If installing `policy-fp8/`, `dflash2-fp8/` or `dflash2-nvfp4/` would change that selection, setup stops before
downloading any models. Give FlashRT a separate directory by setting
`MODELS_DIR=<directory>` for `scripts/playground_setup.sh --server-only --flashrt` and for `scripts/playground.sh` /
`run.sh`. `playground.env` is read after the command line: when it sets `MODELS_DIR`, change it there, or keep
FlashRT's settings in a file of their own (`PLAYGROUND_ENV=<file>`).

## Set up a node

The node needs an NVIDIA driver that runs CUDA 13, as the rest of this repository does (the environment's PyTorch is
built for CUDA 13.0), `git`, `g++` and a **CUDA 13 toolkit** (`nvcc`): FlashRT's kernel library is compiled on the
node for its GPU, in about a minute (about two on a Jetson AGX Thor). The setup asks for the toolkit before it
installs anything.

```bash
scripts/playground_setup.sh --flashrt                # model server, sim stations and UI
scripts/playground_setup.sh --server-only --flashrt  # the model server alone
```

This installs, each step idempotent:

1. each distinct default policy and drafter pair for the supported GPUs into `.cache/models`. An H100 / H200 uses
   FP8 and the other cards use NVFP4. A node with both an H100 and an A100 gets both pairs, even if you plan to
   launch only one GPU. Use `--precision fp8` or `--precision mixed` to install just one pair;
2. the lockfile of `envs/flashrt` into `envs/flashrt/.venv` (PyTorch with the CUDA 13 runtime and what the `ora`
   package imports on x86-64 and, for Thor, aarch64);
3. `envs/flashrt/install.sh`: FlashRT and FlashRT-Nexus at the commits of `sources.env` into `.cache/flashrt`, and
   `libflashrt_hybrid_<library>.so` for every supported GPU architecture of the node (on Thor also the CUTLASS
   headers that library is written on).

`nvcc` is taken from `NVCC`, `PATH`, `$CUDA_HOME/bin` or `/usr/local/cuda/bin`. `FLASHRT_PYTHON` names an
interpreter to use instead of the lockfile environment (step 2 is then skipped), as `SGLANG_PYTHON` does for SGLang.
The image evaluator (`--lmms`) is a separate setup: it runs on SGLang or vLLM.

**A100 / A800 nodes with an older driver.** Clusters with these cards often run a driver from before CUDA 13 (535,
for one). There the environment's PyTorch cannot use the GPU, and the launcher stops with `The NVIDIA driver on your
system is too old`. The driver does not have to change: NVIDIA's CUDA forward-compatibility package for the data
center cards (`cuda-compat-13-2`: a few user-space libraries, in `/usr/local/cuda-13.2/compat` when installed from
the package; NVIDIA's CUDA compatibility guide says which drivers it works with) is enough when it is on
`LD_LIBRARY_PATH` for the setup and for every launch:

```bash
export LD_LIBRARY_PATH=/usr/local/cuda-13.2/compat:$LD_LIBRARY_PATH
NVCC=/usr/local/cuda-13.0/bin/nvcc scripts/playground_setup.sh --server-only --flashrt
```

The CUDA 13 toolkit installs beside the node's older one, which stays the default: `NVCC` (or `CUDA_HOME`) points
the setup at it. `nvidia-smi` keeps showing the driver's own CUDA version. This is how the A800 was run for this
change, on driver 535.183.

On a fresh cloud node the whole setup (checkpoints, environments, library) took 145 s on an H200 and 164 s on an
A100. On a Jetson AGX Thor the environment took 77 s and the library 1 min 49 s, with the board's CUDA 13.2
toolkit. Chats with a video need a complete FFmpeg on the node, as with SGLang (the setup installs the
`ffmpeg` package when the command is missing).

## Run

The playground with this engine, like the others:

```bash
scripts/playground.sh --engine flashrt --gpus 0 --stations 2 --station-gpus 0
scripts/playground.sh --setup --engine flashrt --gpus 0 --stations 2 --station-gpus 0   # a fresh node: setup first
```

One FlashRT server per model GPU (tmux session `<prefix>-flashrt-<i>`), each with an episode for every station
it may serve (`--flashrt-robots N`: episodes per server; the suite pairs stations with servers in turn, a UI tab
uses the first server unless another is picked), the preset's cameras, decode, serving context and text cap. `--precision`,
`--checkpoint` and `--drafter` go to the server when given; everything after `--` goes to FlashRT-Nexus `serve.py`.
Before any session starts, the launcher is asked whether it can serve each GPU with that server's whole command line,
its port and the options after `--` included (its environment, the engine's checkout and library, the card, the
checkpoints, the options): a mistake stops the launch with the launcher's message and nothing is left running.

A headless trial, as in [the evaluation guide](../../docs/workflows/evaluations.md#headless-abc-simulation) with this
engine:

```bash
export ABC_MJB_CACHE="$PWD/.cache/abc-scenes"
scripts/playground_setup.sh --flashrt
PYTHONPATH="$PWD" envs/abc-sim/.venv/bin/python -c \
  'from ora.playground.stations.backgrounds import catalog, ensure_package; catalog(ensure_package())'
scripts/playground.sh --prefix abc --engine flashrt --no-view --no-prewarm \
  --gpus 0 --station-gpus 0 --stations 1 --station-port 8800 --port 8780
PYTHONPATH="$PWD:$PWD/ora/external/abc-rigor" envs/abc-sim/.venv/bin/python \
  -m ora.playground.suite outputs/abc/flashrt --model 18371 --stations 8800 \
  --tasks '^put_plastic_bottles_in_bin$' --seeds 0
```

The model server alone:

```bash
serving/flashrt/run.sh --gpu 0                       # the card's default checkpoints, preset real
serving/flashrt/run.sh --gpu 0 --preset abc-sim      # the simulator's cameras and decode
serving/flashrt/run.sh --gpu 0 --precision mixed     # on an H100 / H200: the NVFP4 pair instead of FP8
```

It listens on `127.0.0.1:18371` and prints `ORA_NATIVE_READY` when the kernels are loaded, the CUDA graphs captured
and the startup turns run: 13 s after the launch on an RTX 5090, 46 s on a Jetson AGX Thor
([Memory and startup](#memory-and-startup)). The socket opens just after this log line. The playground waits for
the listener and checks its address. Standalone clients can poll `http://127.0.0.1:18371/health` for HTTP 200.
The bind address stays on loopback even when forwarding engine options, and `run.sh` holds every TCP listener of
the process there with the repository's guard (`serving/loopback.sh`), as the SGLang launcher does. To attach stations and the UI, start the
server with the preset they use (the simulator's: `--preset abc-sim` above; other cameras than the server's are served
on the slower general path):

```bash
scripts/playground.sh --model ws://127.0.0.1:18371 --preset abc-sim --stations 1 --station-gpus 0
```

From another node, forward the port over SSH and give the forwarded address to `--model`.

| Option | Default | Meaning |
|---|---|---|
| `--gpu N` | 0 | the GPU, by index or UUID; its architecture selects the program and the library |
| `--precision fp8\|mixed` | the card's | which pinned pair of `.cache/models` to serve |
| `--checkpoint DIR`, `--drafter DIR\|none` | from `--precision` | other directories of the same formats; `none`: the policy alone. Without `--precision`, a given policy says which pair it is (on an H100 / H200 the NVFP4 pair is served by naming its directories) |
| `--preset real\|abc-sim` | `real` | the cameras and the decode options (text and action temperature / top-k) of `ora/playground/presets.py` |
| `--cameras HxW,HxW,HxW` | the preset's | top, left wrist, right wrist |
| `--context N` | the preset's (131072) | tokens an episode may keep: every reasoning turn stays for the episode (its frames, about 930 tokens with the `abc-sim` cameras and 1080 with the `real` ones, and its text), action turns do not. More than the preset's `max_text_tokens` (2048). Sets the memory per robot ([Memory and startup](#memory-and-startup)) |
| `--robots N` | 1 | robots that share this model (below) |
| `--port N` | 18371 | loopback only |
| `--print` | | show the engine's arguments, do not start it |
| `-- ...` | | to FlashRT-Nexus `examples/ora_robot/serve.py`: `--no-speculate`, `--serial-jpeg`, `--latency-trace FILE`, `--budget-ms`, ... The server runs in the checkout: give a file after `--` by its absolute path. Each option is one of that entry's, written in full (no abbreviation). The ones the launcher sets from the rows above and the preset (`--policy`, `--drafter`, `--port`, `--camera`, `--robots`, `--max-context-tokens`, `--max-text-tokens`, the four sampling options, `--embodiment-id`) cannot follow `--`: the launcher stops and names its own option. `--host` is accepted and has no effect: the server listens on loopback |

Env: `FLASHRT_PYTHON` (`envs/flashrt/.venv/bin/python`), `FLASHRT_SOURCES` (`.cache/flashrt`), `MODELS_DIR`
(`.cache/models`). FlashRT's pair is the pinned pre-quantized release. Installed alone, FlashRT does not use the
SGLang settings that can name BF16 weights (`CHECKPOINT`, `DRAFTER`, `CHECKPOINT_URI`, `DRAFTER_URI`, the
earlier combined repository of `PLAYGROUND_HF_REPO`) nor unsuffixed `policy` / `dflash2` caches, and says so.
Installed in one run with SGLang (`--sglang --flashrt`), both engines' default pairs are installed and those
settings stay that engine's: a pair only FlashRT reads (the NVFP4 pair beside the other engine's FP8) is still the
release, and for a pair they share the setup reads what the other engine's source holds, before it is copied when
the source is a local directory, and says whether FlashRT can serve it
([Cards and checkpoints](#cards-and-checkpoints)). A models directory holds one Hub snapshot, so FlashRT is not
installed into one that holds the combined repository's. Use
`--checkpoint` and `--drafter` for local quantized weights. Each explicit path skips its corresponding download with `playground.sh --setup`.
The setup reads a given policy as the launcher does: it installs the drafter of the policy's pair (on an H100 / H200
given the NVFP4 policy, the NVFP4 drafter and not the card's FP8 one) and stops when `--precision` names the other
pair or the policy is not a pre-quantized one. Run on its own, the setup takes the policy as
`scripts/playground_setup.sh --server-only --flashrt --given-policy DIR`. The mixed install also
accepts `MIXED_CHECKPOINT_URI` for the NVFP4 policy. FlashRT's own switches are environment variables, e.g. the
prefill arithmetic on SM 9.0 / SM 8.0 (`FRT_SM90_LONG=fp8|s8|bf16`, `FRT_SM80_LONG=s8|bf16`; its
`docs/ora_rtx_sm90.md`, `docs/ora_rtx_sm80.md`, and `docs/ora_thor_sm110.md` for Thor). The playground gives a
session the switches of its own launch; a tmux server started earlier does not add its older ones.

### Several robots on one GPU

`--robots N` keeps one model on the card and gives up to N robots an episode each. Their turns are scheduled stage by
stage (observation, action tokens, reasoning rounds) by earliest deadline, and action turns that wait together share
their weight passes, with each robot's results exactly those it would get alone.

```bash
serving/flashrt/run.sh --gpu 0 --robots 3
```

Two things bound N. Memory: each robot has its own context ([Memory and startup](#memory-and-startup)); a 32 GB
card holds two robots at the default `--context 131072` and four at `--context 32768`. Time: the robots share
the card, so the request time grows with the robots that ask at once
([Several robots on one card](#several-robots-on-one-card): three on an H200 and two on an RTX 5090 stay on the
reference station's clock). The server serves the robots it is given; how many a card carries on time for a given
clock, and which card a robot goes to when there are several, is computed by FlashRT-Nexus's admission from the
stage times the card measured (`examples/ora_robot/cards.py` and `docs/fleet_admission.md` there).

## The protocol it serves

The server in front is this repository's, so the wire protocol is the same, and the backend behind it serves the
parts below (the hello message's capability flags are those of SGLang, with one limit
of its own, `text_top_k_max`). Where it behaves otherwise at an edge is listed under
[What it does differently](#what-it-does-differently):

| Part of the protocol | FlashRT backend |
|---|---|
| Observations, routes, reasoning text, action chunks, task done, debug fields | served. Task done as the route is the task-done message alone, as SGLang does. The debug fields include `server.*` and `anti_stall.*`. SGLang's echo of the applied sampling (`sampling.*`) and token totals (`tokens.*`) is not sent, so the playground's "Applied" line stays empty. With several robots `server.prepare_ms` is not reported, and `server.decode_ms` only by a turn that decoded its own action |
| Decode options per observation (`temperature` / `top_k`, `text_*`, `action_*`) | served, resolved as SGLang does. An action top-k other than the preset's is that turn's own (its action slots run outside the captured graph) |
| Reasoning text at a temperature (`real`: 0.1, top-k 10) | served: speculative sampling against the DFlash 2 drafts, the rule of `greedy_draft_accept`; top-k 1 to 64. SGLang accepts any top-k and reads 0 as none; this limit is in the hello message (`text_top_k_max`), the playground clamps what it sends to it (also a value chosen before the hello), and a request outside it is refused when it arrives |
| Proprioception options (state left out, training noise) | served |
| Operator chat on an observation (`user_chat`; the suite's task-prompt relays), replies without reasoning | served: the first message on the frame, follow-ups as text alone, as in SGLang |
| Chat with an uploaded image or video, chat without an observation, video sampling controls, the video estimate | served. The turn is lowered by this repository's own code (`prepare_media_chat`, as the SGLang server calls it): video sampling within the context, tokens, positions, which video patches leave attention |
| Externally authored plans (`assistant_prefill`) | served |
| Episodes that declare their own cameras | served within `--max-image-tokens` (4096; `0`: only the server's cameras, as in SGLang), on a general vision path that is slower than the server's own cameras |
| Action-turn overrides (`minimum_action_turns`) | unsupported by both engines |

FlashRT-Nexus has a client that walks a running server through the rows above and prints what each turn returned
(23 steps, `PROBE OK` at the end; it does not go to the limits). What the playground's own pilot and suite do at
the limits is tested in `ora/tests/playground/test_engine_limits.py`.

```bash
PYTHONPATH="$PWD" envs/flashrt/.venv/bin/python .cache/flashrt/FlashRT-Nexus/examples/ora_robot/protocol_probe.py \
  --url ws://127.0.0.1:18371
```

## What it does differently

* **The frame sent again after a reasoning turn or a chat reply.** The client sends the same frame again for the
  action. The turn of that frame is computed ahead, under a capsule of the episode state; if the observation that
  arrives is byte-equal (frames, state, decode options) the computed turn is the answer, otherwise the capsule is
  restored and the turn runs. `--no-speculate` turns it off.
* **JPEG decoding.** The cameras of an observation are decoded on a thread each: the same decoder, the same checks,
  the streaming server's parser unchanged. `--serial-jpeg` decodes them one after another, as SGLang does.
  With `--latency-trace` the official server's stages are written; its JPEG stage reads near zero (the frames are
  decoded before it).
* **The server's cameras are its fast path.** The vision tower, the buffers of a turn and the CUDA graphs are built
  for the cameras the server starts with (`--preset` / `--cameras`): 1024 rows a turn for the three 450 x 600
  cameras of `abc-sim`, 1216 for the `real` preset's. A turn with more rows (a long task prompt or chat message,
  uploaded media) is appended in chunks; an episode with other cameras runs on the general vision path.
* **One architecture per process**, and the context (`--context`) is fixed when the server starts: its buffers are
  allocated per robot at start, nothing grows afterwards ([Memory and startup](#memory-and-startup)).
* **At the limits.** An episode that outgrows the context ends with the error `token_limit: context full`. The pilot
  and the suite read it as they read SGLang's context messages: a piloted robot goes home and into
  gravity compensation, the suite scores the trial `token_limit` at once. Room is checked per turn and per verify
  round (a turn that does not fit writes nothing), without reserving a reply's room first, so the error can come in
  the middle of a reasoning turn. A reasoning turn that reaches the preset's `max_text_tokens` is an error that
  closes the session, even when the last verification round ends the turn at the cap. SGLang returns the truncated text and continues.
* **Sampling.** Text top-k is 1 to 64 (above). The repeat guard and the adaptive action temperature are always on;
  an action temperature above the hello's `action_temperature_max` is taken as it is. With one robot,
  `timing.total_ms` and `server.turn_ms` are 0 for a turn that was computed ahead. A Python client
  (`ora/robot/client.py`) sends its `sampling` as given: a text top-k outside the limit is refused with the first
  observation.
* **Several robots on one model** (`--robots`, `--flashrt-robots`). The server plans with its own deadline, 100 ms
  after a request on the station's 166.7 ms period (`--budget-ms`), not with the request's `deadline_budget_ms`,
  and may hold a chunk that starts a robot from rest for up to 60 ms to place it beside the others
  (`--phase-hold-ms`). `timing.total_ms` runs from a request's arrival to its chunk, so the wait behind the other
  robots and the hold are the server's time in the pilot's split of a round trip, not the link's;
  `server.turn_ms` is the turn's own time. Every robot's buffers are allocated at start: the playground's default of four stations asks
  for four at the preset's context, which a 32 GB card does not hold ([Memory and startup](#memory-and-startup):
  lower `--context` or `--flashrt-robots`).
* **Media turns need FFmpeg and the checkpoint's processor**, as with SGLang: the setup installs FFmpeg
  when it is missing; the processor is loaded while the server starts.
* **Model restart.** Restart the model manually if the server stops serving.
* **Streaming only.** The image evaluator (`scripts/eval`, `--lmms`) uses SGLang for Ora or vLLM for MolmoAct2.

## Measurements

The single-robot tables are measured with this repository's own tools: the reference station and the suite client
(`ora/playground`), three 450 x 600 cameras (the `abc-sim` preset), the pinned checkpoints, and the official server
on the same machine. The several-robots tables and the A100 row are measured with FlashRT-Nexus's `robots.py`
(virtual robots on the station's clock); memory is what the server prints when it is ready.
A *request* is the client's time from sending an observation to receiving the answer: an *action request* is
answered with an action chunk, a *request with reasoning* with reasoning text.

### One robot, closed loop

The tables retain historical TensorRT-LLM results for the same cards, checkpoints, tasks and seeds. That backend has been retired.

| Card | Checkpoints | Action request p50 / p95, FlashRT | TensorRT-LLM | With reasoning p50, FlashRT | TensorRT-LLM | Task success, FlashRT | TensorRT-LLM |
|---|---|---|---|---|---|---|---|
| RTX 5090 | NVFP4 pair | **51.2 / 54.6 ms** | 95.1 / 100.6 ms | **132.0 ms** | 250.2 ms | 11 / 15 | 9 / 15 |
| RTX PRO 6000 Blackwell | NVFP4 pair | **54.7 / 57.4 ms** | 88.0 / 92.4 ms | **145.2 ms** | 241.5 ms | 22 / 30 | 22 / 30 |
| H100 | FP8 pair | **58.5 / 65.3 ms** | 104.9 / 109.5 ms | **148.3 ms** | 253.1 ms | 11 / 15 | 11 / 15 |
| H200 | FP8 pair | **47.2 / 49.7 ms** | 92.4 / 94.6 ms | **124.2 ms** | 219.5 ms | 12 / 15 | 12 / 15 |
| Jetson AGX Thor | NVFP4 pair | **164 / 174 ms** | 420 / 423 ms | | | 11 / 16 | 10 / 16 |
| A100 80 GB, A800 | NVFP4 pair | **96 - 97 ms** | does not run | | | | |

How each row was taken:

* **RTX 5090, H100**: 3 tasks (count one into opaque box, in-hand transfer, turn mug right side up) x seeds 0 - 4,
  the station in real time with GPU rendering.
* **RTX PRO 6000 (seeds 0 - 9), H200 (seeds 0 - 4)**: the same 3 tasks on cloud containers without GPU graphics,
  where the station renders on the CPU in lockstep: the latencies are the model's, the success rates are not
  comparable with the real-time rows.
* **Jetson AGX Thor**: latency on real-time 60-chunk runs of one task; success on the six tasks whose simulator
  assets were on the board (16 episodes), in lockstep. TensorRT-LLM there is the server with its SM110 patches.
  Neither server keeps the station's 166.7 ms chunk clock on the board, so a Thor serves one robot on a slower clock.
* **A100 80 GB, A800**: one virtual robot on the station's clock (below); SGLang does not run on SM 8.0.
  The A100 was a cloud node with a current driver; the A800 has driver 535 and ran through the forward-compatibility
  libraries ([Set up a node](#set-up-a-node)).
* Actions are sampled, so single episodes flip between runs; the per-task counts are in FlashRT-Nexus's
  `examples/ora_robot/README.md`.

To repeat a FlashRT measurement, use the headless trial in [Run](#run) with the row's tasks and seeds.
The suite writes each trial's request times (`model_ms`, one per
action chunk, a reasoning turn before it included) next to its result.

### Several robots on one card

Virtual robots on the reference station's clock (a chunk every 166.7 ms, its answer due 101.3 ms after the
request), 100 chunks each: request p50 and the share of chunks that arrived in time.

| Robots | H100, FP8: FlashRT `--robots 4` | TensorRT-LLM, a process per robot | SGLang, one engine |
|---|---|---|---|
| 1 | **59 ms, 99 %** | 107 ms, 1 - 2 % | 121 - 124 ms, 1 - 2 % |
| 2 | **60 - 64 ms, 99 %** | 215 - 218 ms, 1 % | 175 - 177 ms, 1 % |
| 3 | 63 - 95 ms, 71 - 99 % | no third process (31.5 GB each) | 222 - 226 ms, 0.5 % |

| Robots | H200, FP8: FlashRT `--robots 4` | TensorRT-LLM, a process per robot | SGLang, one engine |
|---|---|---|---|
| 1 | **47 ms, 99 %** | 94 ms, 99 - 100 % | 89 - 90 ms, 99 % |
| 2 | **47 ms, 99 %** | 173 - 196 ms, 6 % | 118 - 123 ms, 7 - 22 % |
| 3 | **62 - 74 ms, 99 %** | 279 - 293 ms, 3 % | 157 - 161 ms, 4 % |

On an RTX 5090 with the `real` preset's cameras, two robots are served at 58.6 ms (p95 61.4 ms) with 99.5 % of
their chunks in time; three (at `--context 32768`) at 86.2 ms (p95 109.0 ms) with 87 % in time, so that card keeps
two robots on this clock. On an A100 80 GB and an A800 one robot is served in time at 96 - 97 ms.

The virtual robots are FlashRT-Nexus's client of the streaming protocol (the same client measured the three
engines above):

```bash
PYTHONPATH="$PWD" envs/flashrt/.venv/bin/python .cache/flashrt/FlashRT-Nexus/examples/ora_robot/robots.py \
  --url ws://127.0.0.1:18371 --clients 3 --chunks 100 --out outputs/robots
```

### Memory and startup

Memory allocated when the server is ready (the device reports about 1.7 GiB more), and the time from the launch of
`run.sh` to `ORA_NATIVE_READY` with the checkpoints in the page cache:

| Card | `--context` | 1 robot | 2 robots | 4 robots | Ready after |
|---|---|---|---|---|---|
| RTX 5090, 32 GB (`real` preset) | 131072 (default) | 19.5 GiB | 27.6 GiB | does not fit (nor do 3) | 13 s |
| | 32768 | 15.4 GiB | 17.5 GiB | 19.6 GiB | 13 s |
| | 16384 | 14.8 GiB | | 17.0 GiB | 13 s |
| Jetson AGX Thor, 122 GiB unified (`abc-sim` preset) | 131072 | 17.8 GiB | | | 46 s |

From two robots on, each robot adds about 4.1 GiB at 131072 tokens, 1.1 GiB at 32768 and 0.6 GiB at 16384. An
H200 with two robots at 131072 used 32.5 GB. The context to choose is the longest episode: 131072 is what the other
engines serve; 16384 holds about a dozen reasoning turns, and on Thor at 16384 the failed episodes of two of the
six tasks ended with the context full, on both engines.

### The step alone

In process, without the server (observation to action chunk, medians of 30): 47 ms on an RTX 5090, 46 ms on an H100
with the FP8 pair, 43 ms on an H200, 97 ms on an A100 80 GB and on an A800. Kernel-level numbers, numerics and the
teacher-forced checks against exact arithmetic are in FlashRT's `docs/ora_rtx_sm120.md`, `docs/ora_rtx_sm90.md`,
`docs/ora_rtx_sm80.md` and `docs/ora_thor_sm110.md`.

## Tests

This repository's side is covered on the CPU, with no checkout and no network: `ora/tests/scripts/test_serve_flashrt.py`
(what `serve.py` asks of the engine for each preset, the checkpoints it picks, what it refuses),
`test_playground_flashrt.py` (the setup and the launch, with stand-ins for the node's tools), `test_install_flashrt.py`
(`envs/flashrt/install.sh` against local repositories), and `ora/tests/playground/test_engine_limits.py` and
`test_text_top_k_limit.py` (the pilot, the suite and the hello at the engine's limits).

The engine's tests are where its code is. With the checkouts of the setup (its environment is synced without
`pytest`: `uv pip install --python envs/flashrt/.venv/bin/python pytest` first):

```bash
cd .cache/flashrt/FlashRT-Nexus && PYTHONPATH="$OLDPWD" "$OLDPWD"/envs/flashrt/.venv/bin/python -m pytest -q \
  tests/test_ora_robot_session.py tests/test_ora_robot_fleet.py
```

runs the backend, the fleet and the choice of program per card against a stand-in model (no GPU, no checkpoint).
FlashRT's kernel, model and session tests need the card and the checkpoints
(`.cache/flashrt/FlashRT/tests/test_ora_rtx_*`, see its docs).

## Moving to another FlashRT commit

Change `FLASHRT_REV` (or `FLASHRT_NEXUS_REV`) in `envs/flashrt/sources.env` and run the setup again: the checkout
moves and the library is rebuilt. `serve.py` uses two files of the checkout: the table of cards
(`examples/ora_robot/targets.py`) and the server entry it runs (`examples/ora_robot/serve.py`, whose options it also
reads for what follows `--`).

The setup moves its own checkouts (detached, in `.cache/flashrt`) only when nothing in them is lost: local changes to
tracked files, a file in the way of one the new commit has (ignored ones included), or a git lock, stop it with the
reason. A new checkout is made in a scratch directory of that run (`<name>.incoming.<random>`) and moved into place
when it is whole; the run removes that directory when it fails or is interrupted, and nothing else in the sources
directory. A checkout on a branch, or a worktree, is a developer's: the
setup leaves it where it is and the launcher does not compare it with the pin. The library is built beside the
previous one and takes its place when the build has finished. The launcher takes a library of the setup's checkout
only with the record of that build (`.cache/flashrt/build/<library>/.built`), so after a build that failed or was
stopped it asks for the setup again and does not start the previous commit's library. One setup at a time works in a
sources directory; a second one waits for the first.

## Troubleshooting

| Message | Cause | Fix |
|---|---|---|
| `nvcc not found` | no CUDA toolkit on the node | install the CUDA 13 toolkit, or set `NVCC` / `CUDA_HOME` |
| `... is CUDA 12` | the toolkit is older than the environment's runtime | use a CUDA 13 toolkit (beside the older one: `NVCC=<its nvcc>`) |
| `The NVIDIA driver on your system is too old` | the driver predates CUDA 13 (535 on many A100 / A800 clusters) | a driver for CUDA 13, or NVIDIA's forward-compatibility libraries on `LD_LIBRARY_PATH` ([Set up a node](#set-up-a-node)) |
| `FlashRT cannot serve GPU N ...; nothing was started` | the launcher refused the playground's options (its message is the line above) | what that message says |
| `no FlashRT Ora program for SM x.y` | the GPU is not in the table above | serve it with another engine |
| `this GPU is served with --precision ...` | that checkpoint pair is not served on this card | use the pair named in the message |
| `libflashrt_hybrid_<library>.so is not built` | the setup ran on a node with another GPU | run the setup on this node |
| `CUTLASS not found` | the Thor library's headers were not fetched | run the setup with network access, or set `CUTLASS_DIR` |
| `token_limit: context full` | an episode kept more rows than `--context` (the suite: `token_limit`) | start the server with a larger `--context` |
| `... holds ... weights (config.json); FlashRT serves --precision ...` | the directory holds BF16 weights or the other pair, e.g. from another engine's setup with `CHECKPOINT_URI` / `DRAFTER_URI` | install FlashRT's pair with a `MODELS_DIR` of its own (in `playground.env` when it is set there); a given directory: give one of that pair, or `--precision` |
| `... the earlier combined repository ...` | `PLAYGROUND_HF_REPO` for another engine, or a models directory with its snapshot (BF16) | install FlashRT's pair with a `MODELS_DIR` of its own |
| `Installing ... would make SGLang select it instead of ...` | the models directory has a local `policy/` or `dflash2/` that SGLang uses while the precision's own directory is absent | install FlashRT's pair with a `MODELS_DIR` of its own and launch FlashRT with the same one |
| `... is not a complete policy checkpoint` / `model.safetensors is incomplete` | a copy that stopped, or an export without the release's files | install or copy the checkpoint again (a copy from `MIXED_CHECKPOINT_URI` that stopped is resumed by the setup) |
| `--lmms and --flashrt are separate setups` | the image evaluator has no FlashRT backend | set them up in two runs; evaluate on SGLang or vLLM |
| `--context N: an episode needs more than ...` | the context is not larger than one reasoning turn's cap (`--context 0` is such a context, not the preset's) | a larger `--context`, or none for the preset's |
| `--robots cannot follow --: the launcher sets it from --robots` (or another option) | an option after `--` that the launcher sets itself | give the launcher's option, before `--` |
| `... after -- is not an option of the engine's entry (written in full)` | an abbreviation, or an option the pinned entry does not have; the message lists the ones it has | write the option in full |
| `... has a space in its path` | FlashRT's kernel build scripts do not take such a path | another `FLASHRT_SOURCES` (or checkout location) |
| `text_top_k ... top 1 to 64 tokens` | a client sent a text top-k outside the engine's range at a temperature | send 1 to 64 (`text_top_k_max` in the hello message) |
| `... is at <commit>; this checkout pins <commit>` | the engine's checkout or library is from another revision of this repository | run the setup again |
| `libflashrt_hybrid_<library>.so has no record of a finished build` | the last build of the library failed or was stopped | run the setup again; a failed build's log is `.cache/flashrt/build/<library>/build.log` |
| `... has local changes, which moving it to <commit> would overwrite` | files of the setup's checkout were edited | commit them on a branch (the setup leaves a branch alone) or discard them, then run the setup again |
| `.../.git/index.lock exists` | a git command is running in the checkout, or one stopped there | let it finish, or remove the lock yourself; then run the setup again |
| `the policy given to FlashRT (...) is the mixed pair, not --precision fp8` | `--checkpoint` and `--precision` name different pairs | leave `--precision` out, or give a policy of that pair |
| `... holds an FP8 weight without its row scales` | the weights are FP8 in another layout than this repository's releases | export the checkpoint with this repository's tools, or use the released pair |
