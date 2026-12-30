# Playground with SGLang or FlashRT, DFlash2 and ABC simulation

One script brings up the whole demo on one GPU node. For the step-by-step setup, start with
[playground-quickstart.md](playground-quickstart.md); this page is the reference.

```bash
scripts/playground.sh --setup --gpus 0,1 --stations 6 --station-gpus 2,3
```

| piece | what runs | tmux session | listens on (127.0.0.1 only) |
|---|---|---|---|
| model | `serving/sglang/cluster.sh`: one SGLang engine per `--gpus` GPU (data parallel), one `omni_yam.front`; or `--engine flashrt`: `serving/flashrt/run.sh` per model GPU | `demo-model` / `demo-flashrt-<i>` | front `:18371`, engines `:18372..` + Unix sockets (FlashRT: `:18371+i`) |
| stations | `ora/playground/station_server.py --adapter abc_da`, one ABC MuJoCo sim per UI client, cameras on EGL (`--station-gpus`), the 3D view on Vulkan and as a viser scene | `demo-station-<i>` | `:8790+2i` (viser `+1`) |
| prewarm | `ora/playground/tools/prewarm_scenes.py`: compiles task × robot × seed scenes into the shared cache | `demo-prewarm` | – |
| web | `ora/playground/server.py`: UI + proxy, assigns each browser tab a free station and a model session | `demo-web` | `:8770` |
| link | `--link-cmd CMD` restart loop (your tunnel or proxy, `PORT` set) | `demo-link` | – |

Every piece starts in parallel and is gated on its own readiness line (`OMNI_READY` / `engines ready`,
`STATION_READY`, `AGENT_UI_READY`). Each listener is checked to be loopback; a non-loopback bind stops that session.
Stop everything by session name with `scripts/playground.sh --stop` (never `tmux kill-server`).

**3D view.** The page shows the station's scene in one of two ways, with one shared camera:

- **In the browser (WebGL).** Each sim station also serves its scene as a viser scene on a loopback port
  (`--view-port`, station port + 1; `stations/viser_view.py`). The UI host proxies it under `/view/<port>/`. The browser
  draws it at native resolution, and the camera moves with no round trip. Meshes go as viser draws them: up to 32k faces
  untouched, denser scans (a bottle is 300k faces) clustered on the finest grid that fits; textures at most 2048 px,
  as JPEG. A first scene is ~10 MB; a task, robot or background switch sends only the meshes that differ from the
  scene the browser has (0.1-10 MB), and the wheel zooms as it does on the frames. Scenes are built on the view's own thread after a reset
  returned, and the live pose is a 30 Hz copy on a pose thread: the physics thread does nothing for the view.
- **Frames from the station.** Each station also draws the view with MuJoCo's Filament renderer (headless Vulkan) in
  the viser look (three.js's materials, default lights and environment map, ACESFilmic + sRGB tone mapping as a lookup table,
  the untone-mapped background and fading floor, and the page's soft shadows: its shadow maps' lattices, bias and
  lookup, worked out from depth views; `stations/filament_view.py`). Meshes are flat shaded as the page's are
  (one normal per face, on the model's full meshes; built once per mesh and kept across scenes). Frames go to the page
  as JPEG on the station's websocket, at the canvas' own device pixels, at most 30 fps (60 while the page drags the
  camera), and only when something moved. Two to eight are in flight: more while they come back as fast as the
  fastest did, so a drag keeps ~50 fps over a 100 ms round trip, fewer once they queue. While the camera is dragged a 720p frame is ~17 ms
  (two views: the colour pass and a depth view for the shadows; the moving bodies take the scenery's shadow overlay);
  once camera and scene rest, one full frame follows (moving bodies relit in shadow sample by sample, 55-75 ms).
  JPEG is ~6 ms more, all on the view's own cores. Needs `libvulkan1` (setup installs it; else `PLAYGROUND_VULKAN_LIB=DIR` with `libvulkan.so.1`).

The frames show first (the first one is drawn before `STATION_READY`) and through every task or robot switch. The
browser's own view takes over when its meshes are in (each scene ends with a mark node; a hook in the proxied viser
page reports the scene once every mesh before the mark is mounted, ~1 s after a switch); the station then stops
drawing frames (`view {pause}`). A
browser without hardware WebGL keeps the frames. `?view=frames` or `?view=webgl` in the page URL forces one.

**Camera parts in the 3D view.** The crank scene is the ABC evaluation's task XML, whose cameras are bare blocks. Both
views draw them as the YAM cell's D405s, housing and mount, as on the linear gripper's scene
(`stations/view_parts.py`): view-only geoms in geom group 4, which no MuJoCo camera draws, with no mass and no
contacts, in the cameras' own optical-frame bodies. A wrist housing sits where the YAM cell carries it, 29 mm and
25 degrees from the task XML's wrist optical frame. The cameras the model sees through, their frames and the physics
stay the task XML's (the same bit for bit with and without the parts). The Robot panel shows the corresponding housing and mount in the thumbnail for each hardware combination.

**Task previews.** `ora/playground/tools/prewarm_previews.py --workers 8` renders the top-camera shot of every
task into the scene cache (`previews/`), so the Scene panel's preview is a file read. A missing one is rendered on
first use.

**CPU layout.** Each station gets its own 6 cores at the top of the node (server, physics, cameras, 3D view ×3:
`PLAYGROUND_CPUS_SERVER / _PHYSICS / _CAMERA / _VIEW`), and the model runs on the cores below them, so rendering,
physics and inference never share a core. A station's cores are kept on one NUMA node (a 3D view split across two
sockets draws about a quarter slower); on a node too small for this layout nothing is pinned. A station's background
scene compiles (its prefetch, below) run at low priority on the model's cores (`PLAYGROUND_CPUS_COMPILE`), never on a
station's.

## 1. Setup

`scripts/playground.sh --setup` installs the runtime for the selected engine, station and precision. For a separate install, choose the command that matches the machine's role.

| Role | Command |
|---|---|
| SGLang and sim stations | `scripts/playground_setup.sh` |
| Sim stations using a remote server | `scripts/playground_setup.sh --station-only` |
| Model server without stations | `scripts/playground_setup.sh --server-only` |
| FlashRT server with sim stations and UI ([`serving/flashrt`](../serving/flashrt/README.md)); launch with `--engine flashrt` | `scripts/playground_setup.sh --flashrt` |
| FlashRT model server without stations | `scripts/playground_setup.sh --server-only --flashrt` |
| Real YAM station using a remote server | `scripts/playground_setup.sh --real` |

Add `--precision mixed` for a mixed-precision model or `--voice` for dictation and spoken replies. The sim setup checks out the pinned `abc-rigor` submodule, installs `envs/abc-sim` from its lockfile, and builds the shared-scene helper. Setup logs are under `logs/setup-<step>.log`.

The model-server setup downloads the selected policy and DFlash2 drafter to `MODELS_DIR`. SGLang accepts `--precision bf16`, `fp8` or `mixed`. Mixed precision requires Blackwell GPUs. FlashRT serves the released `fp8` and `mixed` pairs on its own list of cards and does not take BF16 weights ([serving/flashrt](../serving/flashrt/README.md#cards-and-checkpoints)). Use `--drafter none` for policy-only inference. Use `--checkpoint` and `--drafter` to select local model files. SGLang loads the released drafter directly.

## 2. Model server: many concurrent clients

`--gpus 0,1` starts one engine per GPU. The front distributes sessions across engines. Each engine accepts `--max-clients` sessions (default 6). The FP8 preset uses a 131,072-token context and allows 2,048 text tokens per turn. The four 2,304-chunk ABC tasks can exhaust a 65,536-token budget.

SGLang reads precision from each checkpoint. It uses the upstream Ora streaming recipe for the detected GPU and enables private attention eviction for each robot. A standalone FP8 server accepts `--dflash .cache/models/dflash2-fp8 --max-context-tokens 131072 --max-text-tokens 2048`.

Pass extra `serve.py` flags after `--`. To use a model server that is already running instead, give `--model ws://127.0.0.1:PORT`
(repeatable: the first is preferred, the others are fallbacks). Weights and CUDA graphs take about 3–5 min. The stations
and the web come up meanwhile, and the web waits for the front.

## 3. Stations and the scene cache (fast switches, flat memory)

Each browser tab gets its own station and model conversation (kept across reloads; freed 45 s after the tab
closes). With every station in use, a new tab waits for a free one. Home (one click on the Home button) and Zero
Joint (a double-click on it) end the conversation (the model's context and the transcript are cleared; the next
instruction starts a new one). A new conversation acts from the home pose: with the arms elsewhere (after Zero
Joint), the station moves them home before the model's first step. Pause then continue never does. Switching the
task, robot variant / gripper, camera preset, background or seed is meant to finish in under 0.5 s:

- **`ora/playground/stations/scene_cache.py`**: compiled MuJoCo models are cached by content. The key covers the scene XML, the
  configs, the MuJoCo version, and the abc-rigor and ora commits plus any uncommitted diff. Each scene is
  stored **once per node** as a shared image in `ABC_MJB_CACHE` (`/dev/shm/abc-mjb`). Every station maps it
  copy-on-write in about 1 ms. A miss compiles in a forked child, and node-wide there is one compile per key (lock file).
  A second after every reset the station prefetches, in the background, what the next click needs: the next seed's
  scene (the Scene panel's Confirm), a random variation's (the seed the panel's rotate icon picks first: `spare_seed`
  in the station's description) and the same task and seed on every other Robot-panel combination (a robot swap
  keeps task, seed and background). One forked copy of the station fans out into `ABC_PREFETCH_JOBS` (3) compile
  workers, `ABC_PREFETCH_SLOTS` (4) node-wide: with no slot free it waits for one, and the next reset supersedes it
  (its workers finish the scene they are on and stop). The cache is LRU-capped at `ABC_MJB_MAX_GB` (450, and never
  more than 90% of its filesystem); a scene compiled on speculation that no client has opened yet is evicted first.
  The launcher gives the cache settings to each station's own command: a tmux session does not inherit the launcher's
  environment.
  What a load computes besides the compile is kept node-wide too, by content (`meta/`): the asset metadata abc_sim
  reads from files or compiles an asset for (object bounds, the dish rack's, the letter blocks' glyph masks), and the
  mug-hanging evaluator's handle openings (0.4 s a mug in Python otherwise), read back as the same values. The
  variant lists of the object libraries are kept there as well, keyed like a scene by the checkout: the clutter,
  put-relative and conveyor tasks otherwise list their library on every load, parsing each variant's XML on the
  shared filesystem (0.3 s, more when it is busy).
  `inhand_transfer`'s construction draws an object for a scene the first reset replaces; the station seeds it, so that
  scene is one cached scene, not a compile. The painted-block scene of the spelling tasks' appearance variants, which
  abc_sim compiles on every load apart from the env's compile point, is a cached scene as well, compiled by the env
  (so it carries the env's camera parts).
- **`stations/gl_scene.py`**: one GL context per station for its whole life. Mesh display lists are keyed by
  content and reused across switches, and collision-only meshes are never uploaded. Captures are byte-identical to
  a fresh context.
- **memory = C + N × c**: C is the shared scene cache, about 105 MB a scene (every task × every Robot-panel
  combination × both backgrounds at seed 0 is about 500 GB of `/dev/shm`). c is each
  station's private memory, about 0.4–0.7 GB (MjData, its written pages, GL lists). The launcher sets
  `GLIBC_TUNABLES=glibc.malloc.hugetlb=1:glibc.malloc.mmap_threshold=4194304`, and stations `malloc_trim` after every
  switch so freed scene memory goes back to the OS.
- **Prewarm (on by default in simulation)** compiles all ready tasks × every combination the Robot panel can pick
  (station × gripper × top camera) for seed 0 (or `--prewarm SEEDS`) in the background at low priority, so even
  first-time switches hit the cache. Every station starts on seed 0 and a new task opens on seed 0, the warm one.
  Cached scenes are skipped; the stations' own parts are warmed first, then gripper and camera swaps, and the pass
  stops when the cache reaches its cap (past it each new scene would evict one warmed before it): give
  `ABC_MJB_MAX_GB` what the node has. `--no-prewarm` turns it off. Scenes that are never prewarmed compile once
  (1–25 s) and are cached for every station after that.

Measured on 8×H200 (MuJoCo 4.0.1, warm cache):

| switch | single client |
|---|---|
| camera | 0–10 ms |
| reset | 90–270 ms |
| task | 165–250 ms |
| robot | 130–300 ms |

- 5 async clients: 94% of switches under 0.5 s.
- 10 clients switching at the same instant: 75% under 0.5 s, p90 0.5–1.1 s.
- 0 errors in 480 random switches.

### Presets (`ora/playground/presets.py`, `--preset`, the UI's Settings → Preset)

A preset is the episode setup besides the task: the station's cameras and sim clock, the model frames on the wire and
the decode defaults. Adaptive action temperature is the model server's default (on) in every preset.

| preset | cameras (model frames, HxW) | frames | clock | text T / k · action T / k |
|---|---|---|---|---|
| `abc-sim` (default) | ABC catalog, all three rendered natively at 450x600 (shadows off, reflections on, 2 offscreen samples) | JPEG 85 | lockstep | 0.0 / 10 · 0.05 / 25 |
| `real` (the real station; selectable on a sim station too) | YAM box: 1280x720 renders; top crop 960x540 at (160, 180) → 540x960, wrists zoom 0.5 → 360x640 (rig `yam`: its 320x512 / 200x320 topics) | JPEG 85 | real time | 0.1 / 10 · 0.6 / 25 |

The `real` preset sets playback speed to 1.0, the gripper mode to `FORCE_POS`, and a 3,600-second deadline. On a sim station it applies the YAM box cameras, real-time clock and decoding settings. SGLang takes camera shapes per episode. See [real station alignment](real-alignment.md).

The ABC Crank preset uses the pinned `abc-rigor` task definitions, randomized resets and MuJoCo 4.0.1.

### Sim clock

`abc-sim` defaults to lockstep. Choose `--sim-clock realtime` at launch or change **Settings → Sim clock** in the UI. The headless suite uses the station's selected clock.

- In lockstep, physics pauses at the start of a chunk's last 33 ms interval until the successor arrives. The station captures a model observation at each chunk start. Reasoning turns also pause physics.
- In real time, a late chunk causes playback to extrapolate for one interval and hold the arm until the new chunk can blend in. Physics continues on the wall clock.
- Station metrics report `sim_clock`, lockstep stalls and time spent waiting (`stalls`, `stall_s`), and real-time `underflows`.

### Headless ABC and reasoning suites

The driver runs a suite (`ora/playground/suites/abc_crank.json`: 29 ABC tasks × seeds 0–19, 768
chunks or 2304 for the four long tasks, its three prompt overrides, 120 s request timeout, and a 4 h trial timeout that only stops a stuck trial: with the lockstep clock a
trial's wall time depends on the load, not on its result) on the
running stations and model servers, like the UI's pilot: pipelined execute with a capture at each chunk start, and
reasoning turns repeat the observation.

- each trial runs on its station's setup (preset + clock): it resets and sends the preset's frames and decode on every
  observation.
  The engine's applied values are echoed back (`debug_fields`) and saved per trial as `applied_sampling`.
- `eval_defaults.resolve_prompt` with the suite's prompt overrides.
- the model ending the session ("task complete") is termination `task_done`. The queued chunks play out (`drain`),
  then the final success is scored.
- a full model context (the session's 131072 tokens) ends the trial as `status: error`, termination `token_limit`:
  a scored failure that the suite records immediately.
- a trial that fails on a station or infra error goes back on the queue (up to 3 attempts); a dead station
  restarts and the suite backs off. A trial that still fails is an error, scored as a failure.
- the suite pins the scenes' source: `abc_crank.json` names abc-rigor `48701ce`, and the suite stops if the checkout
  differs. Every trial records `revisions` (ora and abc-rigor commits).
- in `put_plastic_bottles_in_bin` and `throw_plastic_bottles_in_bin`, a bin tilted more than 60° from
  upright earns no bottle credit.
  Earlier runs using `254140d` could score a tipped bin as a success. On restart, the suite stops before running
  new trials if a selected result records an abc-rigor revision that conflicts with the suite pin. Use a fresh
  output directory when changing revisions. Results without a recorded revision cannot be checked.
- every trial starts in the plain ABC cell: the suite sets the plain background before its reset (a sim station
  starts on the UI default, loft walls and a marble table, and a UI user may change it; walls and table top are
  visual only, but the cameras see them).
- `OUT/report.json` contains per-task successes, completed trials and errors, plus the overall success percentage.
- `--record DIR`: every trial's episode MCAP (below) at `DIR/<task>/seed-XXX.mcap`, a stale file of a re-run trial
  replaced; the path is in the trial's json (`recording`). Without the flag nothing is recorded.

The reasoning suites are `v1` (62 tasks), `games_v4` (4 games) and `puzzles_v1` (9 puzzles). The single-node guide shows how to start the stations and select a suite. [Headless ABC instructions](workflows/evaluations.md#headless-abc-simulation)

### Episode recording (MCAP): `recording.py`, `mcap_log.py`

One `.mcap` per episode, written by the station that ran it, for both the ABC sim and the real YAM station. It
needs the `mcap`, `mcap-protobuf-support`, `foxglove-schemas-protobuf` and `av` packages (in `envs/abc-sim` and
`envs/yam-hardware`); without them the station reports it and the button stays hidden.

- **UI**: the record button under Robot / Scene. Red = recording; press again to stop. Every reset ends the
  episode's file and starts the next one. The station writes each file under `--record-dir` (playground.sh default
  `$AGENT_UI_LOGS/recordings`), then pushes `recording {saved}`, and the browser fetches it from
  `/api/recording?name=` (only files saved for that browser's own session).
  - Chromium: starting asks for a folder (`showDirectoryPicker`, the File System Access API). Each file streams
    into that folder.
  - Firefox has no folder picker, so each file is a normal download. Firefox's own save dialog is the path choice
    when Settings > Downloads > "Always ask you where to save files" is on; otherwise files go to Downloads. A
    one-time note says so when recording starts.

  A browser cannot write to a laptop path while the file is being recorded: the file lives on the node, and the
  laptop gets it whole once it is finalized. The browser never sends a server path; the server strips `path`.
- **Suite**: `--record DIR` (above) sends `record {on, path}` after each reset and `record {on: false}` after
  scoring.
- **Cameras**: `foxglove.CompressedVideo` H.264 inside the MCAP, not PNG frames and not a separate MP4.
  - Settings: libx264 veryfast/zerolatency, crf 20, one access unit per message, a keyframe with SPS/PPS every 30
    captures.
  - One file holds everything, so Foxglove plays the cameras in sync with the joints and text. An episode is a
    single artifact, and no MP4 muxer or finalize step can lose the video on a crash.
  - Frames are encoded once per policy capture: exactly the frames the model got, before the wire JPEG.
  - A 768-chunk episode is 23 MB with 3 × 769 frames at 450×600; PNG would be around 1 GB.
  - The frames are lossy, so the exact pixels are not kept. For bitwise frames, rerun the lockstep episode.
- **Never touches the robot**:
  - The control thread copies one 58-float row into a preallocated ring (`TickRing.push`, 0.8 µs). It takes no
    lock and does no IO.
  - The event loop does bounded `put_nowait`s; a full queue drops and counts.
  - A policy capture only gets a `capture_seq`. A separate copy thread memcpys its frames into a free
    shared-memory slot (numpy releases the GIL); no free slot means its frames are dropped and counted.
  - A drain thread ships the ring to the writer every 20 ms.
  - A spawned writer process (nice 10) does all serialization, H.264 encoding and disk IO.
  - `.mcap.partial` becomes `.mcap` only after flush, fsync and a no-overwrite link. Stop or reset finalizes the
    file off the control and event threads with a deadline; past it, the writer is killed and the partial file is
    kept.
  - Drop counters are in `/episode` end and in the saved notice.

| topic | type | content |
|---|---|---|
| `/episode` | JSON | start (task, seed, preset, clock, rig, revision), conventions, forwarded model protocol events, home / zero / reset, end (reason, drop counts, message counts) |
| `/observation` | JSON | per policy capture: `capture_seq`, request id, 20D state, q, copy time, shapes, wire quality, metrics |
| `/observation/image/{head,left_wrist,right_wrist}` | `foxglove.CompressedVideo` (h264) | the capture's model frames |
| `/policy/observation` | JSON | what the client sent the model (images stripped), `capture_seq`, `replay` for a reasoning repeat |
| `/policy/action` | JSON | raw 20D EEF chunk before IK, `eef.step_N`, turn / observation identity |
| `/action` | JSON | planned 14-joint knots after IK, `position.step_N`, identity, stationary flags |
| `/action_intp` | `foxglove.JointStates` | per-tick command, 12 arm joints |
| `/state` | `foxglove.JointStates` | per-tick measured position (+ velocity, effort on the real YAM) |
| `/motor` | JSON | normalized grippers (position, velocity, effort, command), `sim_time_s` |
| `/execution` | JSON | chunk_start / chunk_done (metrics) / fault / error / home / zero |
| `/policy/reasoning` | JSON | one reasoning turn's text, completed or interrupted |
| `/logs` | `foxglove.Log` | errors, faults |

**Sim state, for a later re-render** (sim station only): next to `<episode>.mcap`, the station saves the compiled
scene (`<episode>.mjb`, MuJoCo's binary model) and `<episode>.simstate.npz` (sim time, `qpos`, mocap poses, 30 Hz,
from the control loop; a copy of three arrays per sample, no IO on the control thread). With the scene they give
every body's pose at every sample, so another renderer (Blender, for example) can replay the episode exactly.

**Per-step token log** (suite): `OUT/<task>/seed-XXX.steps.jsonl`, one line per action turn, written live
(`tail -f`): wall time, chunks sent, observation number, the model context (`resident_tokens`), the input tokens
processed so far, the output text and action tokens so far, the reasoning turns, the turn time.

**Export to plain files**: `recording_export.py` writes each camera as an MP4, every JSON topic as
`events.jsonl` (prompt, routes, reasoning, chats, done, observations and actions without images), the per-tick
joints as `state.csv`, and, from the sim state, `body_poses.npz` (every body's world position and quaternion per
sample, with the body names):

```bash
envs/abc-sim/.venv/bin/python ora/playground/tools/recording_export.py RECORDINGS/<task>/seed-XXX.mcap OUT_DIR
```

### Voice: `voice_worker.py` (`--voice`)

One process serves dictation and the spoken replies to every tab: faster-whisper `large-v3-turbo` (int8/float16) and
Kokoro-82M, about 2.5 GB on one GPU, shared by all clients (requests are batched, not one model per client). With
`envs/voice` set up (`playground_setup.sh --voice`), `playground.sh` starts it as `<prefix>-voice` on `--voice-gpu`
(default: the last station GPU) and the web server relays the page's `/voice` socket to it; `--voice URL` uses one
that is already running. Without it the page falls back to `whisper-cli` and the browser's own voice.

- **Dictation** is live: the page sends the recording as it grows (500 ms pieces) and the text so far appears while
  you speak; the final text follows the stop by about a quarter second. The hint row under the message bar names the
  microphone in use and, when nothing was recognized, says why (no audio arrived, the input is silent with its peak
  level, or audio without words).
- **Speech** reads only what the model says after its reasoning (never the `<think>` part, never a grounding), one
  sentence at a time so the first one starts early. Pause, Home, Zero Joint and a new conversation stop it at once.
- Ten clients at once (dictating and listening): partial text p50 / p95 125 / 329 ms, final text 224 / 385 ms, first
  audio 117 / 204 ms. The protocol is at the top of `voice_worker.py`; `--stt-url` sends dictation to an
  OpenAI-compatible speech server instead.

## 4. The link

- **ssh tunnel**: `ssh -N -L 18770:127.0.0.1:8770 <node>`, then open http://127.0.0.1:18770.
- **`--link-cmd CMD`**: any tunnel or proxy CLI that exposes `127.0.0.1:$PORT`, run in a restart loop in the
  `<prefix>-link` session (log `logs/<prefix>-link.log`).

## Options and environment

`scripts/playground.sh --help` lists everything. Common ones:

- `--prefix` sets the tmux and log names, so two demos can share a node.
- `--station-port` sets the base port; `--task` and `--variant` set the initial scene.
- `--diagnostics JSONL` lets the UI display routing diagnostics from a file you supply.
- `--record-dir DIR` is where the stations write the UI's episode MCAPs (default `$AGENT_UI_LOGS/recordings`).

Environment:

- `CHECKPOINT`, `DRAFTER` (as the flags), `SGLANG_PYTHON`, `ABC_PYTHON`, `FLASHRT_PYTHON`, `FLASHRT_SOURCES` (`--engine flashrt`, which takes its checkpoints from the flags only);
- `AGENT_UI_LOGS` (`./logs`);
- `ABC_MJB_CACHE`, `ABC_MJB_MAX_GB`, `ABC_PREFETCH` (1), `ABC_PREFETCH_SLOTS`, `ABC_PREFETCH_JOBS`;
- `VOICE_URL` (as `--voice`), `VOICE_PYTHON` (`envs/voice/.venv/bin/python`), `VOICE_GPU` (as `--voice-gpu`), `VOICE_PORT` (8779);
- `YAM_WHISPER_CLI` / `YAM_WHISPER_MODEL`: dictation without the voice service (whisper.cpp `whisper-cli` + `ggml-tiny.en-q5_1.bin`, one recording at a time).
