# Playground quickstart

The playground runs SGLang or FlashRT with the ABC simulation stations and web UI. The same UI drives
a real YAM robot. SGLang supports an optional DFlash2 drafter.

For each component in more detail, read [playground.md](playground.md).

## One-line start

Start simulation from the Ora checkout on a fresh GPU node.

```bash
scripts/playground.sh --setup --gpus 0 --stations 1
```

Real robot (the `real` preset), on the YAM box, with a model server at `ws://127.0.0.1:18371`:

```bash
scripts/playground.sh --setup --preset real --station-adapter yam_real --model ws://127.0.0.1:18371
```

With `--engine sglang` (the default), select `--precision bf16`, `fp8` or `mixed`. Mixed precision requires Blackwell GPUs. `--engine flashrt` serves the released `fp8` and `mixed` pairs, on the cards of [serving/flashrt](../serving/flashrt/README.md#cards-and-checkpoints).

| Preset | Use | Cameras | Frames | Clock | Text T / k | Action T / k |
|---|---|---|---|---|---|---|
| `abc-sim` (default) | ABC simulation, the reference evaluation | 3 × 450 × 600 | JPEG 85 | lockstep | 0.0 / 10 | 0.05 / 25 |
| `real` | YAM box | 1280 × 720 renders; top: crop 960 × 540 at (160, 180); wrists: zoom 0.5 | JPEG 85 | real time | 0.1 / 10 | 0.6 / 25 |

Both presets serve 131,072 context tokens, 2,048 text tokens for each turn and FP8 weights
(`ora/playground/presets.py`).

## 1. Requirements

- An x86-64 Linux GPU node with a CUDA 13 driver and toolkit. SGLang uses `nvcc` to build kernels on first launch. Set `CUDA_HOME` to select a specific toolkit or CUDA wheel. Otherwise, the robot and image launchers look for an executable `bin/nvcc` under `/usr/local/cuda-13.4`, `/usr/local/cuda-13.0` and `/usr/local/cuda`, in that order. If none is found, they leave `CUDA_HOME` unset for SGLang to discover CUDA. The reference B200 run uses eight GPUs per node.
- Network access to Ora, its pinned abc-rigor submodule, the simulator assets and the Hugging Face model files.
- Enough disk for the selected model precision, locked Python environments, sim assets and scene cache. Setup uses `apt-get` for missing system libraries. It supports root or passwordless `sudo` on Debian/Ubuntu.

## 2. Get the code

Clone `main` and initialize the pinned simulation dependency.

```bash
git clone --branch main https://github.com/amazon-far/Ora.git
cd Ora
git submodule update --init ora/external/abc-rigor
```

## 3. Model and asset sources

Setup downloads the selected policy and optional DFlash2 drafter using the commit pinned for each repository in `scripts/playground_models.py`. [Amazon-FAR Ora collection](https://huggingface.co/collections/Amazon-FAR/ora-6b20afcb4bc1fc17457e350c)

| `--precision` | Policy repository and local directory | Drafter repository and local directory |
|---|---|---|
| `bf16` | `Ora-BF16` → `policy` | `Ora-DFlash2-BF16` → `dflash2` |
| `fp8` | `Ora-FP8` → `policy-fp8` | `Ora-DFlash2-FP8` → `dflash2-fp8` |
| `mixed` | `Ora-NVFP4` → `policy-nvfp4` | `Ora-DFlash2-NVFP4` → `dflash2-nvfp4` |

Each policy includes its chat template, processor and action codec. The quantized checkpoints include their weights and scales. `MODELS_DIR` defaults to `.cache/models`. Run `scripts/playground_setup.sh --models-only --precision fp8` to install one pair. Add `--skip-drafter` to download only the policy and serve it with `--drafter none`.

For an alternative model cache, local/S3 exports, simulator asset mirror or prepared SGLang environment, copy `playground.env.example` to the gitignored `playground.env` and set the relevant variables. To use exports already on disk, pass `--checkpoint DIR --drafter DIR`. The packed NVFP4 drafter includes its calibration scales.

The simulator verifies its downloads against the SHA-256 digests in the pinned abc-rigor manifest.

## 4. Set up the node

```bash
scripts/playground_setup.sh                           # SGLang, FP8 sources, simulation and UI
scripts/playground_setup.sh --sglang --precision mixed # SGLang, mixed weights, simulation and UI
scripts/playground_setup.sh --station-only            # Simulation and UI for a remote model
scripts/playground_setup.sh --server-only --sglang    # SGLang model host
scripts/playground_setup.sh --flashrt                 # FlashRT playground: playground.sh --engine flashrt (serving/flashrt/README.md)
```

Setup installs the Python environments from their lockfiles, verifies the pinned upstream SGLang revision, builds the shared-scene helper and fetches the assets for abc-rigor revision `48701ce`. Each step logs to `logs/setup-<step>.log`. On the YAM box, run `scripts/playground_setup.sh --real` to install the hardware environment and select its CAN adapters and cameras.

## 5. Start the playground

Choose one launch configuration at a time. If the one-line example is still running, stop it with `scripts/playground.sh --stop` before switching. `--setup` installs the dependencies and weights for each configuration on first use. To use your own models, pass `--checkpoint DIR --drafter DIR`.

Start SGLang with 2 model GPUs and 6 simulation stations:

```bash
scripts/playground.sh --setup --gpus 0,1 --stations 6 --station-gpus 2,3
```

To enable [SGLang streaming optimizations](../serving/sglang/README.md#optional-streaming-optimizations) on a single station, run

```bash
scripts/playground.sh --setup --gpus 0 --stations 1 -- --speculation text-only --action-tail combined
```

The script prints `Playground ready` when the servers and stations are ready. On a fresh Blackwell node, SGLang compiles CUDA kernels during warmup. Follow the engine logs under `logs/<prefix>-model/` to see startup progress.

In simulation, the script also compiles the scenes of all tasks and robots into a shared cache, in the background at
low priority. Then the first change of task, robot or background is fast. The stations do not wait for it. To turn
it off, add `--no-prewarm`.

The simulation clock is `lockstep` by default: the simulation waits for the model, as in the reference evaluation. To
run the simulation in real time, add `--sim-clock realtime`, or change Settings › Sim clock in the UI.

### Precision

SGLang supports the following precision selections for the policy and its DFlash2 drafter.

| `--precision` | Policy and drafter | Model GPU |
|---|---|---|
| `bf16` | BF16 weights | Hopper or Blackwell |
| `fp8` (default) | Per-channel FP8 linear weights | Hopper or Blackwell |
| `mixed` | Calibrated NVFP4 MLP projections and FP8 for the remaining quantized projections | Blackwell |

For `fp8`, SGLang uses native FP8 weights and activations in its quantized linear layers. The mixed recipe uses NVFP4 weights and activations for MLPs and row-scaled FP8 weights for the other eligible projections.

```bash
scripts/playground.sh --setup --engine sglang --precision mixed --gpus 0 --stations 1
```

SGLang reads the released DFlash2 directory directly. Use `--drafter none` for target-only decoding.

## 6. Open the UI

The UI listens on `127.0.0.1:8770` only. On your computer, open an SSH tunnel:

```bash
ssh -N -L 18770:127.0.0.1:8770 <your-node>
```

Then open http://127.0.0.1:18770 in your browser.

To use a different tunnel or proxy, add `--link-cmd "<your command>"`. The script runs the command again if it stops,
and sets `PORT` to the UI port.

### UI controls

| Control | Location | Function |
|---|---|---|
| Chat box, Stop | Chat | Send a task to start the policy. Stop stops it. |
| Home (one click) | Robot | Moves the arms to the home pose slowly and opens the grippers. |
| Home (double-click): Zero Joint | Robot | Moves all joints to 0 slowly and opens the grippers. |
| Resume | Robot (real) | Continues after a fault hold. |
| Gravity compensation | Robot (real) | On: you can move the arms by hand. Off: the arms hold their position. |
| Gripper | Settings › Gripper (real) | Changes the gripper mode (MIT or FORCE_POS) and its limits. |
| Preset, Sim clock | Settings | Changes the cameras, decoding and clock. |
| Record (round button, top bar) | Header | Records the episodes to MCAP files. Push again to stop. |

### Record episodes

The record button saves one `.mcap` file for each episode, in simulation and on the real robot. The file contains the
camera video (H.264), the joint states, the commands, the model input and output and the reasoning text. Open it in
Foxglove. The station writes the file to `logs/recordings` (or `--record-dir`). Then the browser downloads it.

The suite records all trials if you add `--record /path/to/your/recordings`.

## 7. Run the ABC simulation evaluation

The headless runner uses the same model server and station ports as the playground. Follow the single-node guide to select a precision, run one seeded trial or a full suite, and inspect the results. [Headless ABC instructions](workflows/evaluations.md#headless-abc-simulation)

## 8. Use the real robot (YAM box)

Use the Ora checkout on each machine.

1. Install the real-robot environment on the YAM box.

   ```bash
   scripts/playground_setup.sh --real
   ```

2. Start the model on the GPU node with the real camera shapes. Select the engine and precision there.

   ```bash
   scripts/playground.sh --setup --preset real --engine sglang --precision fp8 --gpus 0 --stations 0 --no-prewarm
   ```

3. On the YAM box, forward the model port over SSH and leave the tunnel open. You can also give the station an authenticated gateway URL and `--model-headers`.

   ```bash
   ssh -N -L 18371:127.0.0.1:18371 <gpu-node>
   ```

4. In a second terminal on the YAM box, start the real station and the UI.

   ```bash
   scripts/playground.sh --preset real --station-adapter yam_real --model ws://127.0.0.1:18371
   ```

To draw the simulation's own robot in the 3D view, export its scenes once on a machine with the sim environment
and copy the directory to `.real-scenes/` in the checkout on the YAM box (the same MuJoCo version on both):

```bash
PYTHONPATH="$PWD:$PWD/ora/external/abc-rigor" MUJOCO_GL=egl envs/abc-sim/.venv/bin/python ora/playground/tools/export_scenes.py /path/to/your/real-scenes
```

The `real` preset uses the YAM box cameras, JPEG frames, the real-time clock and the FORCE_POS gripper mode. The Robot
panel picks the robot drawn (default: YAM cell, linear grippers), and Settings › Cameras the render size, crop and
zoom of the three real cameras. In the UI,
Settings › Gripper changes the gripper mode (MIT or FORCE_POS) and its limits. Gravity compensation must be on to
change the gripper mode.

For the systemd services on the YAM box, read `envs/yam-hardware/station/README.md`.

**WARNING: Hold the arms and keep the grippers clear before you start or stop the station. The arms can move.**

Safety behavior:

- A hardware fault holds the motors in their position. The robot does not move by itself.
- If the model context becomes full while the robot runs, the robot goes to the home position slowly. Then the arms
  go into gravity compensation. The UI shows "Context limit reached".
- Home and Zero Joint move along the station’s return-to-rest ramp over at least three seconds. Home is the
  simulation's start pose. Zero Joint is all joints at zero: park the arms there before you stop the station.
- The bottom-left readout shows the model's time and the network's time for each action chunk. If the network makes
  three chunks in a row late, the run stops, the arms hold, and a window offers a slower playback speed. Nothing
  slows down until you accept it. Far from the model server, start at playback speed 0.5 (Settings › Control).
- A new conversation always acts from the home pose: if the arms are elsewhere (after Zero Joint), the first
  instruction moves them home before the model runs. Pause then continue goes on from where the arms stopped.

## 9. Stop the playground

```bash
scripts/playground.sh --stop
```

This stops the playground launched on this host with the default prefix `demo`. If you launched with `--prefix NAME`, pass the same prefix to `--stop`. For the two-host real-robot setup, stop the station on the YAM box first, then stop the model on the GPU host.

## 10. Troubleshooting

| Problem | Cause | Action |
|---|---|---|
| `give --checkpoint ...` | The path has no `model.safetensors`. | Give the correct policy directory. |
| `give --drafter ...` | The drafter is missing its config or weights. | Give the released DFlash2 directory. |
| `playground Python not found` | The selected role’s environment is missing. | Rerun the launch with `--setup`, or supply the compatible interpreter for that role. |
| `abc-rigor is at ..., the suite requires 48701ce5` | The submodule is at a different commit. | Run `git submodule update ora/external/abc-rigor`. |
| `sessions exist` | A playground with this prefix runs. | Stop it (step 9), or use a different `--prefix`. |
| A part is not ready | Read its log. | Open `logs/<prefix>-<part>.log`. |
