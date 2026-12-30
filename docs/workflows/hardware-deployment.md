# Hardware deployment

Ora's real station runs on the YAM box. It uses `ora.robot` for motor control and camera capture, and the playground UI to connect the station to a policy server. The GPU host can serve the `real` preset with SGLang or [FlashRT](../../serving/flashrt/README.md#cards-and-checkpoints). [Real-station quickstart](../playground-quickstart.md#8-use-the-real-robot-yam-box)

## Prepare the station

During setup, assign the CAN adapters to the left and right arms and the RealSense cameras to the head and two wrists. The station saves their serial numbers in its local `playground.env`. Check the mount geometry, rest pose and camera crop against the installation. Support the arms and clear the jaws before starting. Startup calibrates the grippers. Keep a single station process in control of the CAN buses and cameras.

On the YAM box, from the Ora checkout, install the locked hardware environment.

```bash
scripts/playground_setup.sh --real
```

## Connect the server and station

Start the policy server on the GPU host with the `real` preset so its model inputs match the box camera shapes. Forward the server port to the YAM box over SSH. Once the model is ready, start the station and UI from the box.

```bash
scripts/playground.sh --preset real --station-adapter yam_real --model ws://127.0.0.1:18371
```

The station owns the physical devices, measured-joint feedback, IK and playback. The UI relays observations and actions to the model. The station's 3D view shows the measured joints. Check the three camera roles and the robot state in the UI before starting playback. The paired host commands, camera settings and operator controls are in the [quickstart](../playground-quickstart.md#8-use-the-real-robot-yam-box).

## Control and stopping behavior

The policy consumes a measured 20D end-effector state and emits world-frame Rot6D actions for both arms. The station anchors each chunk to that observation and uses its IK and joint playback implementation. Measured velocity, leader/follower separation and feedback freshness are monitored on the robot host. The real preset starts the box grippers in FORCE_POS mode.

An operator can hold playback or select gravity compensation from the Robot panel. A UI disconnect returns the station to gravity compensation. Stop the UI before stopping the station. Verify motor disable acknowledgments on shutdown. For the service launch commands and shutdown configuration, see the [YAM Box station guide](../../envs/yam-hardware/station/README.md). The [alignment report](../real-alignment.md) records calibration, capture, control and fault behavior.
