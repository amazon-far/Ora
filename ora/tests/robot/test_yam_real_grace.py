"""yam_real's grace window (set_variant: the Robot panel's scene compile, then SETTLE_S) on the fake YAM hardware
(fake_yam; no rig, no 3D view): a measured overspeed in the window still holds the station, a stalled bus still
latches nothing, and a fault latched before the window stays live in it until its device recovers."""

import sys
import time

import numpy as np
import pytest

from ora.tests.robot import fake_yam


class Lurch:
    """A fake arm's joint state whose joint 3 reports 8 rad/s until ``until`` (the monitor trips at 6 rad/s, 20 ms)."""

    until = 0.0

    def __init__(self, state):
        self.pos, self.speed, self.eff, self.timestamp = state.pos, state.vel, state.eff, state.timestamp

    @property
    def vel(self):
        fast = self.speed.copy()
        fast[2] = 8.0 if time.monotonic() < self.until else fast[2]
        return fast

    @vel.setter
    def vel(self, value):
        self.speed = value


@pytest.fixture(scope="module")
def station():
    with pytest.MonkeyPatch.context() as patch:
        for name in [m for m in sys.modules if m.split(".")[0] in ("can", "i2rt", "pyrealsense2")]:
            patch.delitem(sys.modules, name)  # install() replaces these: the real ones are back after this module
        fake_yam.install()
        from ora.playground.stations import yam_real

        st = yam_real.YamRealStation(view=False)
        st.variant = yam_real.DEFAULT_VARIANT  # no view: the three pieces of set_variant that need one
        st._check_variant, st._bind_scene = (lambda variant: variant), (lambda model: None)
        with st.hw.left._state_lock:
            st.hw.left._joint_state = st.lurch = Lurch(st.hw.left._joint_state)
        yield st
        st.close()


def _chunk(st):
    """Resume and queue one slow 64-row chunk (as submit does)."""
    time.sleep(max(0.0, st.grace - time.monotonic()))
    st.resume()
    rows = np.repeat(st.joints().astype(np.float64)[None], 64, 0)
    rows[:, 1] += np.linspace(0.0, 0.1, 64)
    job = sys.modules[type(st).__module__].Job(time.monotonic(), rows, [False, False])
    with st.lock:
        st._drop("the next test")
        st.lease = True
        st.pending.append(job)
    job.started.result(timeout=2.0)


def _play(st, compile_scene):
    """Play a chunk, then pick another robot in the Robot panel."""
    _chunk(st)
    st._scene_model = compile_scene
    st.set_variant(f"another robot {time.monotonic()}")


def _held(st, seconds=0.5):
    end = time.monotonic() + seconds
    while not st.faults and time.monotonic() < end:
        time.sleep(0.005)
    with st.lock:
        return dict(st.faults), st.engine


def _lurch(st, seconds=0.1):
    st.lurch.until = time.monotonic() + seconds


def test_overspeed_during_the_scene_compile_holds(station):
    _play(station, lambda variant: (_lurch(station), time.sleep(0.3)))
    faults, engine = _held(station)
    assert "measured_overspeed" in faults.get("left arm", "") and engine is None


def test_overspeed_in_the_second_after_the_compile_holds(station):
    _play(station, lambda variant: time.sleep(0.1))
    assert time.monotonic() < station.grace
    _lurch(station)
    faults, engine = _held(station)
    assert "measured_overspeed" in faults.get("left arm", "") and engine is None


def test_overspeed_during_grace_holds_even_if_the_same_arm_fails_to_write(station, monkeypatch):
    _play(station, lambda variant: None)
    monkeypatch.setattr(station.hw.left, "write_fail", True)
    end = time.monotonic() + 0.3
    while not station.hw.write_errors[0] and time.monotonic() < end:
        time.sleep(0.005)
    assert "command write failed" in (station.hw.write_errors[0] or "")
    _lurch(station)
    faults, engine = _held(station)
    assert time.monotonic() < station.grace
    assert "measured_overspeed" in faults.get("left arm", "") and engine is None


def test_stalled_feedback_in_the_window_still_latches_nothing(station):
    chain = station.hw.left.motor_chain

    def compile_scene(variant):  # the window's reason: a compile stalls the SDK threads, so feedback looks old
        chain.fail = "stall"
        time.sleep(0.5)
        chain.fail = None

    _play(station, compile_scene)
    faults, engine = _held(station, station.grace - time.monotonic() + 0.3)
    assert faults == {} and engine is not None


def test_a_fault_latched_before_the_click_stays_live_in_the_window(station, monkeypatch):
    """An arm that refused commands before the Robot panel's click still refuses them during the compile and the
    second after: the fault window keeps showing it active, the arm stays without control and Resume is refused."""
    _chunk(station)
    monkeypatch.setattr(station.hw.left, "write_fail", True)
    faults, _ = _held(station)
    assert "command write failed" in faults.get("left arm", "")
    seen = []
    station._scene_model = lambda variant: (time.sleep(0.2), seen.append(station.fault_state()))
    station.set_variant(f"another robot {time.monotonic()}")
    assert time.monotonic() < station.grace
    seen.append(station.fault_state())
    assert [(s["faults"][0]["active"], s["resumable"], s["arms"]) for s in seen] == [(True, False, ["right arm"])] * 2
    with pytest.raises(ValueError, match="still faulted: left arm"):
        station.resume()
    monkeypatch.setattr(station.hw.left, "write_fail", False)  # the arm takes commands again: Resume works here too
    end = time.monotonic() + 0.5
    while station.live and time.monotonic() < end:
        time.sleep(0.005)
    assert time.monotonic() < station.grace
    assert station.resume()["held"] is False
