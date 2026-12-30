# Launch the real-robot playground

Two machines: a GPU host serves the model, and the YAM box (the computer wired to the arms and cameras) runs the
real station and the web UI.

**Hold the arms and keep the grippers clear before you start or stop the station. The arms can move.**

## 1. YAM box: set up the robot and the cameras (once)

```bash
scripts/playground_setup.sh --real
```

This installs the robot environment, then asks which CAN adapter drives the left and the right arm and which
RealSense camera is the top, left-wrist and right-wrist view. The choices are saved by serial number in the
checkout's `playground.env`, which git ignores. Run it again after you swap an adapter or a camera. Keep one station
process in control of the CAN buses and the cameras.

## 2. GPU host: the model

```bash
scripts/playground.sh --setup --preset real --gpus 0 --stations 0 --no-prewarm
```

`--preset real` serves the real cameras' shapes. The GPU host defaults to SGLang and FP8. SGLang also accepts `--precision bf16` or `--precision mixed` on supported GPUs. For [FlashRT](../serving/flashrt/README.md#cards-and-checkpoints), use `--engine flashrt` and let the launcher select the checkpoint pair for your GPU.

## 3. YAM box: the station and the UI

Open the model tunnel in one terminal on the YAM box and leave it running.

```bash
ssh -N -L 18371:127.0.0.1:18371 <gpu-node>
```

Start the station and UI from the Ora checkout in a second terminal on the YAM box.

```bash
scripts/playground.sh --preset real --station-adapter yam_real --model ws://127.0.0.1:18371
```

Startup calibrates the grippers, so keep the jaws clear. Open `http://127.0.0.1:8770` on the YAM box.

## 4. Check before a rollout

- **Cameras.** The three feeds at the top show what the model sees. Each role must show its own camera (top, left
  wrist, right wrist), in focus and unobstructed. Settings › Cameras sets the render size, crop and zoom.
- **Robot state.** The 3D view draws the measured joints. Move an arm by hand in gravity compensation (Robot panel)
  and watch the same arm follow on screen.
- **Starting pose.** Press Home. The arms move slowly to the start pose the model acts from and the grippers open.
  A new conversation always starts from there: if the arms are elsewhere, the first instruction moves them home
  before the model runs.
- **Link.** The bottom-left readout shows the model's and the network's time per action chunk. Far from the model
  server, start at playback speed 0.5 (Settings › Control).

## 5. Start and stop a rollout

Type an instruction and press play. Pause holds the arms where they are, and play continues from there. Home ends the
rollout at the start pose.

- A hardware fault holds the motors where they are. Once it is cleared, Resume in the fault window continues from
  the held pose.
- A full model context sends the arms home slowly, then into gravity compensation. The UI shows "Context limit
  reached".
- If the network is late three chunks in a row the run stops, the arms hold, and a window offers a slower playback
  speed.

## 6. Shut down

Double-click Home for Zero Joint, which parks the arms with every joint at zero. Hold the arms and clear the grippers, then stop the station on the YAM box.

```bash
scripts/playground.sh --stop
```

Run the same command on the GPU host to stop the model server. Close the SSH tunnel with Ctrl-C.

More: [quickstart, section 8](playground-quickstart.md#8-use-the-real-robot-yam-box) ·
[hardware deployment](workflows/hardware-deployment.md) · [YAM box services](../envs/yam-hardware/station/README.md).
