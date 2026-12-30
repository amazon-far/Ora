"""Camera sizes, decoding settings and clocks used by the sim and hardware playgrounds.

The ABC preset renders three 450 × 600 views and uses lockstep simulation.
The YAM box preset crops the head camera to 960 × 540 and scales the wrist cameras to 640 × 360.
"""

SIM, REAL = (0.0, 10, 0.05, 25), (0.1, 10, 0.6, 25)  # text T, text k, action T, action k
SERVING = {"precision": "fp8", "context": 131072, "max_text_tokens": 2048}


def _decode(t):
    return dict(zip(("text_temperature", "text_top_k", "action_temperature", "action_top_k"), t))


JPEG_QUALITY = 85  # every model frame, sim and real, any preset: JPEG at 85 (fixed: no UI or preset changes it)

# camera_shapes: the model frames (top, left wrist, right wrist) as HxW
PRESETS = {
    "abc-sim": {"cameras": "abc-sim", "camera_shapes": ["450x600"] * 3, "sim_clock": "lockstep",
                "decode": _decode(SIM), "serving": SERVING},
    "real": {"cameras": "YAM box", "camera_shapes": ["540x960", "360x640", "360x640"],
             "sim_clock": "realtime", "decode": _decode(REAL), "serving": SERVING, "playback_speed": 1.0, "gripper_mode": "FORCE_POS",  # the drive's own limits: 3 N·m, 30 rad/s (MIT closes too hard)
             "min_action_turns": 0, "deadline_ms": 3600000, "repeat_reasoning_observation": True,
             "camera_pipeline": [{"render": [720, 1280], "crop": [160, 180, 960, 540], "zoom": 1.0},  # x y w h
                                 {"render": [720, 1280], "crop": None, "zoom": 0.5},
                                 {"render": [720, 1280], "crop": None, "zoom": 0.5}]},
}
SIM_CLOCKS = ("lockstep", "realtime")  # sim station clocks; a preset gives the default
SIM_PRESETS = ("abc-sim", "real")  # the sim station: "real" there = the YAM box cameras, decode and real-time clock on the simulated cell
