"""Real YAM playground station, with hardware feedback, streamed observations and first-order hold playback.

The 2 ms control loop monitors cameras, motor and CAN errors, arm feedback and measured motion.
A fault suspends playback and observations while healthy devices keep their last command or
configured gravity compensation. The operator can resume after the fault clears. The hardware
rig defines camera crops and zoom and the robot uses the compiled IK, proprio and playback stack.

  station_server.py --adapter yam_real [--rig yam_box] [--no-view] [--rest-pose rest.json] [--no-gripper-modes]
"""

from __future__ import annotations

import collections
import functools
import json
import os
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np

_SG = Path(__file__).resolve().parents[3] / "serving/sglang"  # omni_yam: YAM kinematics + MJCF
if str(_SG) not in sys.path:
    sys.path.append(str(_SG))
if str(Path(__file__).resolve().parent) not in sys.path:  # the sim station's 3D view modules (filament_view, view_parts)
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from ora.playground.presets import PRESETS  # noqa: E402
from ora.robot import gripper_mode as gm  # noqa: E402
from ora.robot.cameras import model_inputs, resize_camera_rgb, zoomed  # noqa: E402
from ora.robot.poses import HOME_Q, ZERO_Q  # noqa: E402
from ora.robot.yam_hardware import GRIPPERS, RIGS, YamArms, with_devices  # noqa: E402

CONTROL_DT = 1.0 / 30.0  # common.control_dt
JOINTS = [f"left_joint{i}" for i in range(1, 7)] + ["left_left_finger"] + [f"right_joint{i}" for i in range(1, 7)] + ["right_left_finger"]
IDLE_FROM_REST_S = 1.0  # as abc_da: a chunk after a longer hold starts from rest
CAMERAS = ("top camera", "left wrist camera", "right wrist camera")
ARMS = ("left arm", "right arm")
ARM_OF = {"left": ARMS[0], "right": ARMS[1]}
SETTLE_S = 1.0  # startup: every device healthy this long before a fault can latch (settle)
FIRST_FRAME_S = 1.0  # a stream's first frame (RealSense warm-up)
FRAME_S = 0.25  # a camera frame older than this is a fault ...
STALE_S = 0.1  # ... and so is arm feedback this old (its motion monitor's stale_s)
RETRY_S = 3.0  # a fault that outlives its automatic retry this long names what to check
STUCK = "; still failing after an automatic retry: check "
GLARE_FRAC, GLARE_N = 0.7, 3  # a washed-out camera: this share of the view pure white, this many 1 s checks in a row
STOP_HERE = ("measured_overspeed", "leader_follower_separation")  # motion trips held at the measured pose
OVERSPEED = "motion monitor: measured_overspeed"  # the one trip a scene compile cannot cause: kept in its grace window
DEFAULT_VARIANT = "abc_crank|grip=linear"  # the robot shown at start: the YAM cell, linear grippers with their D405 mounts
HIDDEN = ("back_wall", "left_wall", "right_wall")  # a real cell is drawn open: no walls


def camera_pipeline(rig_name):
    """Per camera {render, crop (x y w h), zoom}: yam_box = the real preset's;
    yam = its topics as the model frames."""
    if rig_name == "yam_box":
        return PRESETS["real"]["camera_pipeline"]
    return [{"render": list(s), "crop": None, "zoom": 1.0} for s in RIGS[rig_name].shapes]


def camera_presets(rig_name):
    """The Cameras menu of a real rig: its default pipeline, then whole frames at the capture size, at half of it and
    (where the capture is large enough) at the ABC sim's 450x600; any render size <= the capture can be typed too."""
    shapes, default = RIGS[rig_name].shapes, PRESETS["real"]["cameras"] if rig_name == "yam_box" else rig_name
    whole = lambda sizes: [{"render": list(s), "crop": None, "zoom": 1.0} for s in sizes]  # noqa: E731
    out = [(default, camera_pipeline(rig_name)), ("Full frame", whole(shapes)), ("Half frame", whole([(h // 2, w // 2) for h, w in shapes]))]
    if all(h >= 450 and w >= 600 for h, w in shapes):
        out.append(("ABC 450x600", whole([(450, 600)] * 3)))
    return out


def pipeline_out(c):
    h, w = (c["crop"][3], c["crop"][2]) if c["crop"] else c["render"]
    return (h, w) if c["zoom"] == 1.0 else (zoomed(h, c["zoom"]), zoomed(w, c["zoom"]))


# control path: ora.robot.yamctl (C, GIL-free: IK, FOH playback, ramp, proprio) ------------------------------------
def make_kinematics(rig):
    """encode(q14) -> f32[20] and plan(chunk, anchor, seed, previous) -> (knots, stationary) for the rig."""
    from omni_yam.kinematics import ARM_MJCF, YamKinematics, package_root

    kin = YamKinematics(control_dt=CONTROL_DT)
    default = RIGS["yam"]
    if (rig.station_mjcf, rig.ik_frame_origins, rig.continuity) != (default.station_mjcf, default.ik_frame_origins, default.continuity):
        from ora.robot.controllers import VirtualLeaderEefController
        from ora.robot.yamctl import EefStateEncoder, FastIK

        kin.encoder = EefStateEncoder(str(package_root() / rig.station_mjcf))
        kin.controller = VirtualLeaderEefController(
            model=str(package_root() / ARM_MJCF), arm_joint_names=[f"joint{i}" for i in range(1, 7)] * 2,
            eef_site_names=["grasp_site", "grasp_site"], ik_frame_origins=rig.ik_frame_origins,
            continuity_cost=rig.continuity / (30.0 * CONTROL_DT), acceleration_cost=0.0)
        if kin._fast is not None:
            kin._fast = FastIK(kin.controller)
    if kin._fast is None and os.environ.get("OMNI_FAST_IK", "1") != "0":  # the sim eval's C IK, never a silent mink
        raise RuntimeError("yamctl FastIK unavailable (needs gcc and daqp 0.12.0); OMNI_FAST_IK=0 forces mink")
    return kin


@functools.cache
def _abc_base():
    """stations/abc.py (StationView), loaded by path as abc_da does."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("agent_ui_station_abc_base", Path(__file__).with_name("abc.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_playback(speed, bounds, start, now, recovery):
    from ora.robot.yamctl import LinearChunkPlayback

    return LinearChunkPlayback(CONTROL_DT / speed, bounds, start, now, recovery=recovery, speed=speed)


def make_ramp(start, target, duration_dt, now):
    from ora.robot.yamctl import FixedTargetPlayback

    return FixedTargetPlayback(start, target, duration_dt, 1.0, now)


class Job:
    def __init__(self, identity, knots, stationary, skipped=False):
        self.identity, self.knots, self.stationary, self.skipped = identity, knots, stationary, skipped
        self.started, self.done, self.prepared_at = Future(), Future(), time.monotonic()


class YamRealStation:
    rec_tap = None  # recording: TickRing.push, one row per control iteration (station_server sets / clears it)

    def __init__(self, rig="yam_box", gripper_modes=None, rest_pose=None, task="", view=True, view_port=None, variant=None, settle=True, scenes=None):
        self.scenes = scenes  # exported sim scenes for the 3D view (_scene_model)
        self.rig_name, self.rig = rig, with_devices(RIGS[rig])  # this station's adapters and cameras (its devices file)
        self.name = f"YAM real · {rig}"
        self.pipe = camera_pipeline(rig)
        if [tuple(c["render"]) for c in self.pipe] != [tuple(s) for s in self.rig.shapes]:
            raise ValueError(f"{rig}: camera pipeline renders {[c['render'] for c in self.pipe]} != topics {self.rig.shapes}")
        self.cam_preset = PRESETS["real"]["cameras"] if rig == "yam_box" else rig
        self._set_pipe(self.pipe)
        self.kin = make_kinematics(self.rig)
        m = self.kin.encoder.model
        self.bounds = np.array([m.joint(n).range.copy() if i not in GRIPPERS else [0.0, 1.0] for i, n in enumerate(JOINTS)])
        self.rest = None
        if rest_pose:  # a user-taught 14-joint rest array; Home goes there (else poses.HOME_Q, the sim's home), grippers open
            self.rest = np.asarray(json.loads(Path(rest_pose).read_text())["rest"], dtype=np.float64)
            if self.rest.shape != (14,) or not np.isfinite(self.rest).all():
                raise ValueError("Rest pose must contain 14 finite joint values")
            self.rest[GRIPPERS] = 0.0
        self.task, self.prompt, self.seed = task, task, 0
        self.lock = threading.Lock()
        self.post = ThreadPoolExecutor(1, thread_name_prefix="yam-post", initializer=lambda: _abc_base().pin("camera"))  # JPEG encodes off the control loop
        self.lease, self.mode = False, "relax"  # lease: gravity compensation off (hold)
        self.engine, self.jobs, self.pending, self.had_started = None, {}, collections.deque(), False
        self.speed = float(PRESETS["real"]["playback_speed"])
        self.tail = self.prev = self.anchor20 = None
        self.idle_since, self.last_identity, self.underflows = None, 0.0, 0
        self.captures, self.reset_req, self.reset_motion, self.rest_req, self.rest_motion = [], None, None, None, None
        self.gripper_req = self.velocity_req = None
        self.q, self.timing, self.metrics, self.stop, self._phase = None, {}, {"sim_clock": "realtime"}, False, None
        self.faults, self.live, self.fault_version, self.last_tick = {}, {}, 0, None  # device -> why (latched / now)
        self.fault_since = {}  # device -> when its live fault began
        self.glare_t, self.glare = 0.0, [{"n": 0, "stage": 0, "frac": 0.0} for _ in CAMERAS]  # stage: 0 fine, 1 tuning, 2 tuning failed
        self.settled, self.healthy_since, self.settle_by = False, None, float("inf")  # startup (settle)
        self.grace = 0.0  # until then only an overspeed latches: this process is compiling a scene (its threads stall)
        self.stat = None  # while chunks play: the control timing of the last 5 s, one log line (_timing)
        self.rest_arms = [0, 1]  # the arms the last Home / Zero Joint moved
        start = {"MIT": gm.MIT, "FORCE_POS": gm.FORCE_POS}[PRESETS["real"]["gripper_mode"]]
        self.hw = YamArms(self.rig, CONTROL_DT, gripper_modes=self.rig.gripper_modes if gripper_modes is None else gripper_modes,
                          gripper_start=start)
        self.view = None
        if view:  # the sim station's 3D view, of the rig's MJCF only (chunk lines in its own frame)
            import mujoco

            from omni_yam.kinematics import package_root

            base = _abc_base()
            self.scene_xml = xml = package_root() / self.rig.station_mjcf
            self.variants = base.hardware_variants()  # the Robot panel: the sim's stations, grippers and cameras
            self.variant = self._check_variant(variant or DEFAULT_VARIANT)
            self.view = base.StationView(station=xml)
            self._bind_scene(self._scene_model(self.variant))
        self.viser = None  # the same view drawn by the browser (WebGL, native resolution), posed from the measured joints
        if self.view is not None and view_port is not None:
            import viser_view

            self.viser = viser_view.ViserView(view_port, xml, self.view.home, on_camera=self.view.follow, pose=self._viser_pose, pin=base.pin)
            self.view.on_aim = self.viser.aim
            built = threading.Event()  # its scene is built before the arms start: a build holds the GIL for a while (a late tick)
            self.viser.show(self.view_model, self.view.snapshot(self.viser_data)[2], self.view.scene, built.set)
            built.wait(60)
        sys.setswitchinterval(0.001)  # GIL hand-off <= 1 ms (default 5): the SDK, monitor and control threads meet one beat
        self.hw.quiet = True  # until settled: a startup stall is not a trip to report
        self.hw.open()
        self.hw.relax()  # a clean start: no command on either arm (gravity compensation)
        self.q = self.hw.read()[0]
        self.thread = threading.Thread(target=self._loop, name="yam-control", daemon=True)
        self.thread.start()
        if settle:  # station_server settles it itself, after its own warm-up (make): nothing can latch in between
            self.settle()

    def settle(self, timeout=30.0):
        """Startup, before any client: wait until every device has been healthy for SETTLE_S in a row. Until then the
        arms stay in gravity compensation with no command, nothing latches and no command is admitted (a starting
        process stalls its threads: camera warm-up, the 3D view's first frame). After ``timeout`` what is still
        faulted latches as usual. Under station_server (make) it runs once, after the server's own warm-up."""
        with self.lock:
            self.settled, self.healthy_since, self.settle_by, self.hw.quiet = False, None, time.monotonic() + timeout, True
        while not self.settled and not self.stop:
            time.sleep(0.02)

    def _settling(self, now, live):  # {} while settling; the live faults once settled (or out of time)
        self.healthy_since = None if live else (self.healthy_since or now)
        if (not live and now - self.healthy_since >= SETTLE_S) or now > self.settle_by:
            self.settled, self.hw.quiet = True, False
            return live
        return {}

    # the robot shown (3D view): the sim's hardware variants on the rig's cell ----------------------------------------
    def _check_variant(self, variant):
        base = _abc_base()
        if base.parse_variant(variant)[0] not in {v["id"] for v in self.variants}:
            raise ValueError(f"unknown YAM variant {variant!r}")
        return base.canonical_variant(variant)

    def _scene_model(self, variant):
        """The model the 3D view draws for ``variant``: the simulation's own scene of it when exported (--scenes DIR,
        tools/export_scenes.py: what the sim shows, objects and walls not drawn), else the rig's plain model composed."""
        import mujoco
        import view_parts

        f = view_parts.scene_file(self.scenes, variant) if self.scenes else None
        if f is not None and f.is_file():
            return mujoco.MjModel.from_binary_path(str(f))
        return view_parts.rig_scene(self.scene_xml, _abc_base().variant_cfg(variant), HIDDEN)

    def _bind_scene(self, model):  # the model the views draw, and how its fingers follow the canonical gripper
        import mujoco

        sign = {}
        for e in range(model.neq):  # <joint joint1=left_left_finger joint2=left_right_finger polycoef="0 a ...">
            if model.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT:
                sign[model.joint(int(model.eq_obj1id[e])).name] = (model.joint(int(model.eq_obj2id[e])).name, float(model.eq_data[e][1]))
        with self.lock:
            self.view_model, self.view_data, self.viser_data, self.fingers = model, mujoco.MjData(model), mujoco.MjData(model), sign
        self.view.bind(model)

    def set_variant(self, variant):
        """The Robot panel's pick (station x gripper x cameras, as the sim): the robot the 3D view draws. The arms,
        their SDK grippers and the real cameras are untouched; nothing moves."""
        variant = self._check_variant(variant)
        if variant != self.variant:
            self.grace = float("inf")  # compiling the scene stalls this process's threads: no fault of the robot's
            try:
                self._bind_scene(self._scene_model(variant))
            finally:
                self.grace = time.monotonic() + SETTLE_S
            self.variant = variant
            if self.viser is not None:
                self.viser.show(self.view_model, self.view.snapshot(self.viser_data)[2], self.view.scene)
        return self.describe()

    # control loop --------------------------------------------------------------------------------------------------
    def _loop(self):  # never exits on a fault
        _abc_base().pin("physics")  # the control loop: its own cores
        while not self.stop:
            now = time.monotonic()
            try:
                q, velocity, effort = self.hw.read()
                measured = q if np.isfinite(q).all() else self.q  # never a nonfinite pose (arm_faults reports it)
                with self.lock:
                    self.q = measured
                    live = self._health(now, measured)
                    if now < self.grace:  # a compile ages feedback and frames; it cannot make a joint report overspeed
                        self._latch({d: why for d, why in live.items() if self.settled and OVERSPEED in why})
                    else:
                        self._latch(live if self.settled else self._settling(now, live))
                    self._control(measured, now)
                    if not self.faults:
                        self._observe(measured)
                tap = self.rec_tap
                if tap is not None:  # read-only: one ring row (the command latched this iteration, None = relaxed)
                    tap(now, None, q, self.hw.last_command, velocity, effort)
            except Exception as exc:  # hold and report; the next good tick clears it as a live fault
                with self.lock:
                    self._latch({**self.live, "station": f"control loop error: {type(exc).__name__}: {exc}"[:300]})
                    self._hold()
            try:
                self._timing(now, effort)
            except Exception:  # a diagnostic never stops the control loop
                self.stat = None
            self.last_tick = now
            time.sleep(0.002)

    def _timing(self, now, effort):
        """While chunks play, every 5 s: the control ticks (rate, longest gap), each arm's oldest SDK feedback, the
        chunks that came late (underflows: the arms waited for the model) and each gripper's most-closed command with
        the most-closed measured jaw and peak motor torque (0 = open, 1 = closed). The log's record of a run."""
        if self.engine is None:
            self.stat = None
            return
        st = self.stat
        if st is None:
            st = self.stat = {"t0": now, "n": 0, "gap": 0.0, "age": [0.0, 0.0], "under": self.underflows, "grip": np.zeros((3, 2))}
        st["n"] += 1
        if self.last_tick is not None:
            st["gap"] = max(st["gap"], now - self.last_tick)
        t = time.monotonic()
        st["age"] = [max(a, t - arm.motor_chain.feedback_time) for a, arm in zip(st["age"], (self.hw.left, self.hw.right))]
        command = self.hw.last_command
        if command is not None:
            st["grip"] = np.maximum(st["grip"], [command[[6, 13]], self.q[[6, 13]], np.abs(effort[[6, 13]])])
        if now - st["t0"] >= 5.0:
            grip = "; ".join(f"{side} asked {c:.2f} reached {m:.2f} peak {e:.1f} N·m" for side, (c, m, e) in zip("LR", st["grip"].T))
            print(f"[station] timing: {st['n'] / (now - st['t0']):.0f} ticks/s, longest gap {st['gap'] * 1e3:.0f} ms; arm feedback oldest "
                  f"L {st['age'][0] * 1e3:.0f} ms R {st['age'][1] * 1e3:.0f} ms; late chunks {self.underflows - st['under']} "
                  f"(speed {self.speed:g}, {CONTROL_DT / self.speed * 1e3:.0f} ms per step); grippers {grip}", flush=True)
            self.stat = None

    def _health(self, now, measured):
        """Live faults {device: why}: per camera, per arm. camera and arm feedback deadlines (FRAME_S, STALE_S):
        a late control tick is no fault (the SDK keeps the last command; playback samples by time)."""
        hw, live = self.hw, {}
        frames, errors = hw.cameras.health()
        now_ns, limit = time.monotonic_ns(), FRAME_S
        for name, f, err, t0 in zip(CAMERAS, frames, errors, hw.cameras.started_ns):
            age = (now_ns - (f[2] if f is not None else t0)) / 1e9
            if err is not None:
                live[name] = f"stream error ({age * 1e3:.0f} ms since the last frame): {err}"
            elif f is None and age > FIRST_FRAME_S:
                live[name] = f"no frames for {age * 1e3:.0f} ms (limit {FIRST_FRAME_S * 1e3:.0f} ms)"
            elif f is not None and age > limit:
                live[name] = f"late frame: {age * 1e3:.0f} ms old (limit {limit * 1e3:.0f} ms)"
            elif f is not None and not f[3] and self.captures and now_ns - self.captures[0][1] > 2_000_000_000:
                live[name] = "no global/system sensor timestamps (an observation needs them)"
        live.update(self._glare(now, frames))
        live.update(hw.arm_faults(STALE_S))
        if hw.fault is not None:  # a measured-motion trip: an event, latched here; the monitor re-arms
            if str(hw.fault).startswith(STOP_HERE) and self.mode == "hold":
                hw.set_hold(measured, [i for i in hw.holding() if ARMS[i] not in live])
            side = str(hw.fault).partition(": ")[2].split("_", 1)[0]  # "code: right_joint3=..." -> right arm
            live.setdefault(ARM_OF.get(side, "motion monitor"), f"motion monitor: {hw.fault}")
            hw.reset_monitor()
        # a device still faulted after its automatic retry (a camera reopens its stream, an arm's bus keeps resending):
        # say what to check; the station stays held, so nothing runs on the robot until it is fixed
        self.fault_since = {d: self.fault_since.get(d, now) for d in live}
        for d in live:
            if now - self.fault_since[d] > RETRY_S and "overexposed" not in live[d]:
                live[d] += STUCK + ("its USB cable and port" if "camera" in d else "its power, emergency stop and CAN cable" if "arm" in d else "the robot")
        return live

    def _glare(self, now, frames):
        """A washed-out camera (the model cannot see through it): one automatic exposure pass, off the control loop;
        still washed out after it, a fault (the station holds, nothing runs) until the view recovers."""
        white = lambda im: float((im[::8, ::8].min(-1) >= 250).mean())  # noqa: E731
        if now - self.glare_t >= 1.0:
            self.glare_t = now
            for g, f, i in zip(self.glare, frames, range(3)):
                g["frac"] = white(f[0]) if f is not None else 0.0
                if g["frac"] < GLARE_FRAC:
                    g["n"], g["stage"] = 0, 0 if g["stage"] == 2 else g["stage"]
                    continue
                g["n"] += 1
                if g["n"] >= GLARE_N and g["stage"] == 0:
                    g["stage"] = 1

                    def tune(g=g, i=i):
                        ok = self.hw.cameras.tune(i, lambda im: white(im) < GLARE_FRAC)
                        g["n"], g["stage"] = 0, 0 if ok else 2

                    threading.Thread(target=tune, name="camera-exposure", daemon=True).start()
        return {name: f"overexposed: {g['frac']:.0%} of the view is pure white after an automatic exposure adjustment; check for a lamp or "
                      "reflection in its view, or set its exposure (python -m ora.robot.devices)"
                for name, g in zip(CAMERAS, self.glare) if g["stage"] == 2}

    def _latch(self, live):
        """Latch new faulted devices (first reason kept) and hold: drop queued chunks, captures and requests."""
        new = {d: why for d, why in live.items() if d not in self.faults}
        stuck = lambda x: {d for d, w in x.items() if STUCK in w}  # noqa: E731
        if new or live.keys() != self.live.keys() or stuck(live) != stuck(self.live):
            self.fault_version += 1
        self.live = live
        if new:
            self.faults.update(new)
            print(f"YAM station held: {new}", flush=True)
            self._fail_all("held: " + "; ".join(f"{d}: {w}" for d, w in new.items()))
            self.tail = self.prev = self.anchor20 = None  # the next chunk is planned from a fresh observation
            self.had_started = False

    def _hold(self):  # every holding arm: its last command, bitwise (a relaxed arm stays in gravity compensation)
        if self.hw.holding():
            self.hw.command(self.hw.hold_target.copy(), self.q, self.hw.holding())

    def _arms(self):  # arms with control now (a faulted arm is skipped by Home / Zero Joint / gravity compensation)
        return [i for i in (0, 1) if ARMS[i] not in self.live]

    def _sync(self, measured):  # arms skipped during a fault rejoin the station mode
        hw = self.hw
        if self.mode == "hold" and any(hw.relaxed):
            hw.set_hold(measured, [i for i in (0, 1) if hw.relaxed[i]])
        elif self.mode == "relax" and hw.holding():
            hw.relax(hw.holding())

    def _pose_joints(self, d, q, fingers):  # the measured joints onto the view model (yamctl EefStateEncoder's gripper_ctrl_max)
        for i, name in enumerate(JOINTS):
            x = (1.0 - q[i]) * 0.0475 if i in GRIPPERS else q[i]
            d.joint(name).qpos[0] = x
            if name in fingers:  # the other jaw: the model's own coupling (crank -1, linear +1)
                d.joint(fingers[name][0]).qpos[0] = fingers[name][1] * x

    def _viser_pose(self):  # the browser view's pose thread (30 Hz): model, qpos + mocap from the measured joints
        with self.lock:
            q = None if self.q is None else np.array(self.q, np.float64)
            m, d, fingers = self.view_model, self.viser_data, self.fingers
        if q is not None:
            self._pose_joints(d, q, fingers)
        return m, self.view.snapshot(d)[2]

    def view_frame(self, last):
        """The 3D view's next frame (BGR) and its key, or (None, last) while it would show what ``last`` showed: the
        rig's MJCF at the measured joints (canonical gripper -> finger travel), on the view's own GL context. The
        station server's view thread; display only, never the robot loop."""
        v = self.view
        if v is None:
            return None, last
        with self.lock:
            q = None if self.q is None else np.array(self.q, np.float64)
            m, d, fingers = self.view_model, self.view_data, self.fingers
        if q is None:
            return None, last
        self._pose_joints(d, q, fingers)
        snap = v.snapshot(d)
        if not v.changed(last, m, snap):
            return None, last
        return v.frame(m, v.posed(m, snap[2])), (*snap, m)

    def _fail_all(self, why):
        for job in list(self.jobs.values()) + list(self.pending):
            for f in (job.started, job.done):
                if not f.done():
                    f.set_exception(RuntimeError(why))
        for f, _ in self.captures:
            if not f.done():
                f.set_exception(RuntimeError(why))
        for req in (self.reset_req, self.rest_req, self.gripper_req, self.velocity_req, None if self.rest_motion is None else (self.rest_done,)):
            if req and not req[-1].done():
                req[-1].set_exception(RuntimeError(why))
        self.jobs, self.pending, self.captures, self.engine = {}, collections.deque(), [], None
        self.reset_req = self.rest_req = self.gripper_req = self.velocity_req = self.reset_motion = self.rest_motion = None

    def _control(self, measured, now):  # _control_once
        hw = self.hw
        hold = self.lease and self.settled
        if hold and self.mode != "hold":
            hw.set_hold(measured, self._arms())
            self.mode = "hold"
        elif not hold and self.mode != "relax":
            hw.relax(self._arms())
            self.mode = "relax"
        for name, apply in (("gripper_req", lambda r: hw.select_gripper_mode(r[0], r[1], hold)),
                            ("velocity_req", lambda r: hw.set_gripper_velocity(r[0], hold))):
            req = getattr(self, name)
            if req is not None:  # a request applies only while fresh (< 1 s), relaxed, both drives kp 0
                setattr(self, name, None)
                req[-1].set_result(not self.faults and 0 <= now - req[-2] < 1 and apply(req))
        if not hold:  # lease lost: no command admission; playback, rest and reset end (gravity compensation)
            self._drop("hardware relaxed (gravity compensation)")
            return self._hold()  # an arm skipped while faulted keeps holding
        if self.rest_req is not None or self.rest_motion is not None:
            return self._advance_rest(measured, now)  # Home / Zero Joint: also while held
        if self.faults:
            return self._hold()
        if self.reset_req is not None:
            return self._advance_reset(measured, now)
        self._stream(measured, now)

    def _drop(self, why):
        if self.engine is not None or self.jobs or self.pending:
            for job in list(self.jobs.values()) + list(self.pending):
                for f in (job.started, job.done):
                    if not f.done():
                        f.set_exception(RuntimeError(why))
            self.jobs, self.pending, self.engine = {}, collections.deque(), None
        for name in ("reset_req", "rest_req"):
            req = getattr(self, name)
            if req is not None:
                req[-1].set_result(False)
                setattr(self, name, None)
        if self.rest_motion is not None and not self.rest_done.done():  # a Home in progress ends unreached
            self.rest_done.set_result(False)
        self.reset_motion = self.rest_motion = None

    def _advance_reset(self, measured, now):  # _advance_task_reset: open both grippers, then hold (4 s budget)
        deadline, fut = self.reset_req
        if now >= deadline:
            self.reset_req = self.reset_motion = None
            return fut.set_result(False)
        if self.reset_motion is None:
            target = measured.copy()
            target[GRIPPERS] = 0.0
            self.reset_motion = make_ramp(measured, target, max(0.2, CONTROL_DT), now)
        target, finished = self.reset_motion.sample(now)
        if self.hw.command(target, measured) and finished and np.max(np.abs(measured[GRIPPERS])) <= 0.02:
            self.reset_req = self.reset_motion = None
            fut.set_result(True)

    def _advance_rest(self, measured, now):  # _advance_rest: the rest ramp (yamctl.rest_ramp, >= 3 s), joints near home stop pushing
        if self.rest_req is not None:
            target, t, fut = self.rest_req
            self.rest_req = None
            outside = (target < self.bounds[:, 0]) | (target > self.bounds[:, 1])
            if now - t > 2 or outside.any():
                return fut.set_exception(ValueError("rest target outside joint bounds") if outside.any() else TimeoutError("stale rest request"))
            self.rest_arms, start, target = self._arms(), measured.copy(), target.copy()
            for i in set((0, 1)) - set(self.rest_arms):  # a skipped arm: no motion (it keeps its own last command)
                start[7 * i : 7 * i + 7] = target[7 * i : 7 * i + 7] = (measured if self.hw.hold_target is None else self.hw.hold_target)[7 * i : 7 * i + 7]
            from ora.robot.yamctl import rest_ramp

            self.rest_motion, self.rest_done = rest_ramp(start, target, now), fut
        arms, (target, finished) = self.rest_arms, self.rest_motion.sample(now)
        moving = np.repeat([i in arms for i in (0, 1)], 7)
        close = np.abs(self.rest_motion.target - measured) <= np.deg2rad(5)
        close[GRIPPERS] = np.abs(self.rest_motion.target[GRIPPERS] - measured[GRIPPERS]) <= 0.02
        if (close | ~moving).all() or finished:  # latch the reached position, not the ideal target
            self.rest_motion = None
            self.hw.set_hold(measured, arms)
            return self.rest_done.set_result(bool((close | ~moving).all()))
        target[close & moving] = measured[close & moving]
        self.hw.command(target, measured, arms)

    def _stream(self, measured, now):  # LinearHardwareStream.step (as abc_da._stream, on the wall clock)
        if self.engine is None:
            if not self.pending:
                return
            start = measured if self.hw.hold_target is None else self.hw.hold_target
            self.engine = make_playback(self.speed, self.bounds, start, now, self.had_started)
        e = self.engine
        while self.pending and not e.nq:
            job = self.pending.popleft()
            e.enqueue(job.identity, job.knots, max(job.prepared_at, now), stationary_arms=np.asarray(job.stationary, bool))
            self.jobs[job.identity] = job
        before = e.underflows
        target = e.sample(now)
        self.hw.command(target, measured)
        self.underflows += e.underflows - before
        self.had_started = e.started_once
        for identity, row, count, _ in e.events:
            job = self.jobs.get(identity)
            if job is None:
                continue
            if row == 0 and not job.started.done():  # phase-locked capture at the chunk start
                self.captures.append((job.started, time.monotonic_ns()))
            if row == count:
                self.metrics = self._metrics()
                job.done.set_result(self.metrics)
                del self.jobs[identity]
        e.events.clear()
        idle = e.active_identity is None and not e.nq and not self.pending
        self.idle_since = (self.idle_since or now) if idle else None

    def _observe(self, measured):  # _publish_observation (seamless: no chunk barrier)
        if not self.captures or self.reset_req is not None:  # late / missing frames and timestamps: _health holds
            return
        frames = self.hw.cameras.latest()
        if any(f is None for f in frames):
            return
        now_ns = time.monotonic_ns()
        if now_ns - min(f[2] for f in frames) > 250_000_000 or not all(f[3] for f in frames):
            return
        if now_ns - min(f[1] for f in frames) > 100_000_000:
            return
        obs = {"images": [f[0] for f in frames], "state": np.asarray(self.kin.encode(measured), np.float32),
               "q": measured.astype(np.float32), "metrics": self.metrics, "t_copy": time.monotonic()}
        for f, _ in self.captures:
            if not f.done():
                f.set_result(obs)
        self.captures = []

    def _metrics(self):
        return {"sim_clock": "realtime", "underflows": self.underflows, "mode": self.mode, "faults": list(self.faults),
                "mink_fallbacks": self.kin.mink_fallbacks}

    def _check(self):
        if not self.settled:
            raise RuntimeError("station starting: its devices are settling")
        if self.faults:
            raise RuntimeError("station held (" + "; ".join(f"{d}: {w}" for d, w in self.faults.items()) + "): Resume or Home")

    def _request(self, name, *args, timeout=6.0):
        fut = Future()
        with self.lock:
            setattr(self, name, (*args, fut))
        return fut.result(timeout)

    def submit(self, actions, speed: float = 1.0, lookahead: bool = True) -> Job:
        self._check()  # held: no chunk is admitted (the pilot stops on the error)
        actions = np.asarray(actions, np.float64).reshape(-1, 20)
        if self.anchor20 is None:  # planned before a home / reset: stale, never executed
            job = Job(0.0, None, None, skipped=True)
            job.started.set_result(None)
            job.done.set_result({**self.metrics, "skipped": "chunk planned before home / reset"})
            return job
        with self.lock:
            self.lease = True  # hold position when taking control
            now = time.monotonic()
            rest = self.engine is None or (self.idle_since is not None and now - self.idle_since > IDLE_FROM_REST_S)
            seed = self.q.copy() if self.tail is None else self.tail
            previous = None if rest else self.prev
            anchor = self.anchor20
        t0 = time.monotonic()
        fallbacks = self.kin.mink_fallbacks
        knots, stationary = self.kin.plan(actions, anchor, seed, previous)
        self.timing = {"plan_ms": (time.monotonic() - t0) * 1e3, "fast_ik": self.kin._fast is not None and self.kin.mink_fallbacks == fallbacks}
        for v in (self.view, self.viser):
            if v is not None:
                v.predictions(actions, anchor)
        with self.lock:
            if self.engine is not None and speed != self.speed and self.engine.active_identity is None and not self.engine.nq:
                self.engine = None
            if self.engine is None:
                self.speed = float(speed)
            identity = max(time.monotonic(), self.last_identity + 1e-6)
            self.last_identity = identity
            job = Job(identity, np.asarray(knots, np.float64), stationary)
            self.tail, self.prev = job.knots[-1].copy(), job.knots[-2].copy()
            e = self.engine
            if e is None or (e.active_identity is None and not e.nq and not self.pending):
                self.captures.append((job.started, time.monotonic_ns()))  # late / first chunk: capture from the hold
            self.pending.append(job)
        return job

    def execute(self, actions, anchor, on_tick, speed: float = 1.0, on_start=None):
        """Blocking form (station servers without ``submit``): plan, play, and return the chunk-end metrics."""
        job = self.submit(actions, speed)
        snap = job.started.result()
        if on_start is not None:
            self._phase = snap
            on_start()
        while not job.done.done():
            time.sleep(1 / 30)
            on_tick(self.metrics)
        return job.done.result()

    def _encode(self, obs, jpeg):
        """The model frames: the camera pipeline on the captured topics (debug_episode.model_view), then the JPEGs."""
        self.anchor20 = np.asarray(obs["state"], np.float64)  # the bridge's anchor: the observation's float32 state
        images = model_inputs(self._rendered(obs["images"]), self.crops, self.zooms)
        return {**obs, "images": images, "jpegs": [jpeg(im) for im in images] if jpeg is not None else None}

    def capture(self, snapshot=None, jpeg=None) -> dict:
        if snapshot is None and self._phase is not None:  # blocking execute's on_start: its chunk-start capture
            snapshot, self._phase = self._phase, None
        if snapshot is None:
            self._check()
            snapshot = Future()
            with self.lock:
                self.captures.append((snapshot, time.monotonic_ns()))
            snapshot = snapshot.result(timeout=3.0)
        return self._encode(snapshot, jpeg)

    def capture_started(self, job, jpeg) -> Future:
        out = Future()

        def go(f):
            exc = f.exception()
            if exc is not None:
                return out.set_exception(exc)
            self.post.submit(self._encode, f.result(), jpeg).add_done_callback(
                lambda g: out.set_exception(g.exception()) if g.exception() else out.set_result(g.result()))

        job.started.add_done_callback(go)
        return out

    def drain(self):  # real time: queued chunks play out on their own
        pass

    # UI station surface -------------------------------------------------------------------------------------------
    def joints(self):
        with self.lock:
            return self.q.astype(np.float32)

    def demo_frame(self):  # the top camera's latest frame (image, arrival in monotonic s), for a demo video
        f = self.hw.cameras.latest()[0] if self.hw.cameras is not None else None
        return None if f is None else (f[0], f[2] / 1e9)

    def demo_idle(self) -> bool:  # no model chunk playing or queued (a person may move the arms by hand)
        e = self.engine  # the control loop's own test of idle (_stream)
        return not self.jobs and not self.pending and (e is None or (e.active_identity is None and not e.nq))

    def frames(self):  # the full renders (before crop / zoom), for the camera pipeline display
        frames = self.hw.cameras.latest() if self.hw.cameras is not None else (None,) * 3
        return self._rendered([f[0] if f is not None else np.zeros((*s, 3), np.uint8) for f, s in zip(frames, self.rig.shapes)])

    def views(self):  # live camera tiles: the model frames
        return model_inputs(self.frames(), self.crops, self.zooms)

    def home(self, on_tick, speed: float = 1.0, relax: bool = False, if_away: bool = False, **_):
        """Home (the taught rest pose, else poses.HOME_Q: the sim stations' home) with grippers open.
        ``relax``: then gravity compensation (the idle state) if every moved arm reached it; else they keep holding.
        ``if_away`` (a new run starts from home): nothing happens when the arms are there already."""
        target = HOME_Q.copy() if self.rest is None else self.rest.copy()
        if if_away and float(np.max(np.abs(self.joints() - target))) < 0.05:
            return {**self._metrics(), "at_home": True}
        return self._rest(target, on_tick, "home", relax)

    def zero(self, on_tick, speed: float = 1.0, relax: bool = False, **_):
        """Zero Joint: poses.ZERO_Q (all 14 joints to 0, grippers open), as Home."""
        return self._rest(ZERO_Q.copy(), on_tick, "zero joint", relax)

    def _rest(self, target, on_tick, what, relax=False):
        """The rest ramp from the measured pose (yamctl.rest_ramp: >= 3 s, joint speed / acceleration
        bounds; the UI speed is not used), then hold the reached position. While held: clears the faults that are
        over, moves only the arms with control."""
        with self.lock:
            if not self.settled:
                raise RuntimeError(f"{what}: station starting, its devices are settling")
            if not self._arms():
                raise RuntimeError(f"{what}: no arm has control (" + "; ".join(f"{d}: {self.live[d]}" for d in ARMS) + ")")
            if any(d not in self.live for d in self.faults):
                self.faults = {d: w for d, w in self.faults.items() if d in self.live}
                self.fault_version += 1
            self._drop(what)
            self.tail = self.prev = self.anchor20 = None
            self.had_started, self.lease = False, True
        self.hide_chunk()
        print(f"[station] {what}: from {np.round(self.joints(), 2).tolist()} to {np.round(target, 2).tolist()}, "
              f"faults {self.faults or 'none'}, live {self.live or 'none'}", flush=True)
        try:
            ok = self._request("rest_req", target, time.monotonic(), timeout=20.0)
        except Exception as exc:
            print(f"[station] {what}: not done: {type(exc).__name__}: {exc}"[:400], flush=True)
            raise
        print(f"[station] {what}: {'reached' if ok else 'NOT reached'}, arms moved {[ARMS[i] for i in self.rest_arms]}, "
              f"now {np.round(self.joints(), 2).tolist()}", flush=True)
        if relax and ok:
            self.set_gravity(True)
        skipped = [ARMS[i] for i in (0, 1) if i not in self.rest_arms]
        self.metrics = {**self._metrics(), "reached": ok, "skipped_arms": skipped, "relaxed": bool(relax and ok),
                        "note": f"{what}: skipped {' and '.join(skipped)} (no control), holding it" if skipped else None}
        on_tick(self.metrics)
        return self.metrics

    def hide_chunk(self) -> None:  # also the page's Home / Zero Joint press
        for v in (self.view, self.viser):
            if v is not None:
                v.predictions(np.zeros((0, 20)), None)

    def reset(self, seed, task, variant=None) -> dict:
        """New conversation: hold the measured arm joints, open both grippers (rearranging the scene is manual)."""
        if variant and self.view is not None and self._check_variant(variant) != self.variant:
            return self.set_variant(variant)  # another robot in the 3D view: no reset of the real one
        self.seed = self.seed + 1 if seed is None else int(seed)
        if task:
            self.task = self.prompt = task
        self._check()
        with self.lock:
            self._drop("episode reset")
            self.tail = self.prev = self.anchor20 = None
            self.had_started, self.lease = False, True
        opened = self._request("reset_req", time.monotonic() + 4.0)
        self.metrics = {**self._metrics(), "grippers_open": opened}
        return self.describe()

    def _set_pipe(self, pipe):
        self.pipe = pipe
        self.crops = [tuple(c["crop"]) if c["crop"] else None for c in pipe]
        self.zooms, self.shapes = [float(c["zoom"]) for c in pipe], [pipeline_out(c) for c in pipe]
        self.renders = [tuple(c["render"]) for c in pipe]

    def _rendered(self, images):  # a camera's capture at its render size (cropped to that aspect, then resized)
        return [im if im.shape[:2] == r else resize_camera_rgb(im, r) for im, r in zip(images, self.renders)]

    def set_cameras(self, preset, cameras):
        """Per camera {render, crop [x y w h] | None, zoom}, as the sim: the render is the capture resized (any size up
        to the capture; another aspect is cut from its center), then the crop and zoom; a preset name (camera_presets)
        or no cameras: that preset / the rig's default pipeline."""
        named = dict(camera_presets(self.rig_name))
        if not cameras:
            pipe = named.get(preset) or camera_pipeline(self.rig_name)
        elif len(cameras) != 3:
            raise ValueError("cameras needs three {render, crop, zoom}")
        else:
            pipe = [{"render": [int(v) for v in c["render"]], "crop": [int(v) for v in c["crop"]] if c.get("crop") is not None else None,
                     "zoom": float(c.get("zoom", 1.0))} for c in cameras]
        for name, c, s in zip(("Top", "Left wrist", "Right wrist"), pipe, self.rig.shapes):
            if c["render"][0] > s[0] or c["render"][1] > s[1]:
                raise ValueError(f"{name}: a real camera renders at most its capture, {s[1]}x{s[0]}")
            if errors := _abc_base().pipeline_errors(c):
                raise ValueError(f"{name}: " + "; ".join(errors))
        with self.lock:  # between observations: the next one is encoded with these
            self._set_pipe(pipe)
            key = lambda cs: [(tuple(c["render"]), tuple(c["crop"]) if c["crop"] else None, float(c["zoom"])) for c in cs]  # noqa: E731
            self.cam_preset = next((k for k, p in named.items() if key(p) == key(pipe)), "Custom")
        return self.describe()

    def set_preset(self, name, sim_clock=None):  # real physics runs on the wall clock only
        if name != "real" or sim_clock not in (None, "realtime"):
            raise ValueError(f"unknown preset {name!r} / clock {sim_clock!r} (this station: real, realtime)")
        return self.describe()

    def set_gravity(self, on: bool):
        """Gravity compensation (reposition by hand) on = relax; off = hold the latched position."""
        with self.lock:
            self.lease = not on
        return self.hardware()

    def gripper_mode(self, mode, torque_cap_nm=gm.TORQUE_NM):
        """Both grippers to MIT / FORCE_POS (+ FORCE_POS torque cap); only in gravity compensation."""
        mode = {"MIT": gm.MIT, "FORCE_POS": gm.FORCE_POS}.get(mode, mode)
        self._check()
        if self.lease:
            raise ValueError("Not sent: use gravity compensation with hardware online.")
        if mode not in (gm.MIT, gm.FORCE_POS) or not 0 <= float(torque_cap_nm) <= gm.TORQUE_NM:
            raise ValueError(f"Not sent: torque limit must be between 0 and {gm.TORQUE_NM:g} N·m.")
        ok = self._request("gripper_req", mode, float(torque_cap_nm), time.monotonic())
        return {**self.hardware(), "applied": ok}

    def gripper_velocity(self, rad_s):
        self._check()
        if self.lease:
            raise ValueError("Not sent: both grippers must be online in FORCE_POS and gravity compensation.")
        if not np.isfinite(rad_s) or not 0.1 <= float(rad_s) <= gm.VELOCITY_RAD_S:
            raise ValueError(f"Not sent: velocity must be between 0.1 and {gm.VELOCITY_RAD_S:g} rad/s.")
        ok = self._request("velocity_req", float(rad_s), time.monotonic())
        return {**self.hardware(), "applied": ok}

    def resume(self) -> dict:
        """Operator Resume: only once every fault cleared; the next chunk starts from the held pose."""
        with self.lock:
            if self.live:
                raise ValueError("still faulted: " + "; ".join(f"{d}: {w}" for d, w in self.live.items()))
            if self.faults:
                self.faults, self.fault_version = {}, self.fault_version + 1
            self._sync(self.q)
        return self.fault_state()

    def fault_state(self) -> dict:
        """The UI's fault window: latched devices (active = still faulted now), held, resumable."""
        with self.lock:
            faults = [{"device": d, "detail": self.live.get(d, w), "first": w, "active": d in self.live} for d, w in self.faults.items()]
            return {"faults": faults, "held": bool(faults), "resumable": bool(faults) and not self.live,
                    "arms": [ARMS[i] for i in self._arms()], "version": self.fault_version}

    def hardware(self) -> dict:
        f = self.fault_state()
        return {"online": True, "skipped_arms": [a for a in ARMS if a not in f["arms"]], "gravity": not self.lease, "mode": self.mode, "held": f["held"],
                "fault": "; ".join(f"{x['device']}: {x['detail']}" for x in f["faults"]) or None, "faults": f,
                "gripper": self.hw.gripper_status() if self.hw.drives else None, "joints": self.setpoints()}

    def setpoints(self) -> dict:
        """The measured canonical q14 and the setpoint last sent to the arms (None while they float): radians, each
        gripper 0 = open .. 1 = closed."""
        command = self.hw.last_command
        return {"state": None if self.q is None else [float(x) for x in self.q], "command": None if command is None else [float(x) for x in command]}

    def describe(self) -> dict:
        """No scene: no task catalog, backgrounds or hardware variants (the UI hides those menus); cameras: the rig's
        default pipeline (camera_presets), crop / zoom editable."""
        p = PRESETS["real"]
        wire = lambda pipe: [{"render": list(c["render"]), "crop": list(c["crop"]) if c["crop"] else None, "zoom": c["zoom"],  # noqa: E731
                              "out": list(pipeline_out(c))} for c in pipe]
        return {"task": self.task, "prompt": self.prompt, "seed": self.seed, "state_dim": 20, "gripper": "linear",
                "shapes": [(*s, 3) for s in self.shapes], "preset": "real", "presets": {"real": p},
                "camera_pipeline": {"preset": self.cam_preset, "cameras": wire(self.pipe)},
                "camera_presets": [{"name": k, "cameras": wire(p)} for k, p in camera_presets(self.rig_name)],
                "catalog": [], "backgrounds": [], "view": self.view.describe() if self.view is not None else None,
                **({"variant": self.variant, "variants": self.variants, "arms": _abc_base().ARMS,
                    "hardware": _abc_base().hardware_options(self.variant)} if self.view is not None else {}),
                "view_port": self.viser.port if self.viser is not None else None,
                "sim_clock": "realtime", "hardware_lease": True, "rig": self.rig_name, "home": "rest pose" if self.rest is not None else "home pose",
                "gripper_control": None if not self.hw.drives else {
                    "modes": list(gm.NAMES.values()), "velocity_range": [0.1, gm.VELOCITY_RAD_S], "torque_range": [0.0, gm.TORQUE_NM]},
                "hardware_status": self.hardware(), "fault": self.fault_state()}

    def close(self):
        self.stop = True
        self.thread.join(timeout=2)
        self.hw.close()  # an operator stop (process exit), never a fault
        self.post.shutdown(wait=False)
        if self.viser is not None:
            self.viser.close()
        if self.view is not None:
            self.view.close()


def make(args) -> YamRealStation:
    return YamRealStation(getattr(args, "rig", None) or "yam_box", getattr(args, "gripper_modes", None),
                          getattr(args, "rest_pose", None), args.task if args.task != "hang_mug_on_mug_rack" else "",
                          getattr(args, "view", True), getattr(args, "view_port", None), getattr(args, "variant", None), settle=False,
                          scenes=getattr(args, "scenes", None))
