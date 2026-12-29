"""Rebuild a suite report from selected results without running a station."""

import json
import sys
from unittest.mock import AsyncMock, MagicMock

import msgpack
import pytest

from ora.playground import suite

pytestmark = pytest.mark.cpu


@pytest.fixture
def resume(tmp_path, monkeypatch):
    manifest = tmp_path / "suite.json"
    manifest.write_text(json.dumps({"tasks": ["bottles"], "seeds": [0, 1]}))
    monkeypatch.setattr(suite, "revisions", lambda: {"abc_rigor": None})
    task = tmp_path / "bottles"
    task.mkdir()
    result = dict(status="complete", success=True, preset="abc-sim", sim_clock="lockstep")
    (task / "seed-000.json").write_text(json.dumps(result))
    (tmp_path / "report.json").write_text("previous report")

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["suite", str(tmp_path), "--suite", str(manifest), *args])
        suite.main()
        return json.loads((tmp_path / "report.json").read_text())

    return run


def test_report_uses_only_selected_results(tmp_path, resume, monkeypatch):
    monkeypatch.setattr(suite.Suite, "worker", lambda *args: pytest.fail("unexpected worker"))
    task = tmp_path / "bottles"
    limit = dict(status="error", termination_reason="token_limit", preset="abc-sim", sim_clock="realtime")
    (task / "seed-001.json").write_text(json.dumps(limit))
    (task / "seed-002.json").write_text(json.dumps({"status": "error", "error": "station failed"}))

    report = resume("--seeds", "0,2")
    assert report["setup"] == ["abc-sim", "lockstep"]
    assert (report["trials"], report["error"], report["strict_percent"]) == (2, 1, 50.0)
    assert resume("--seeds", "1", "--model", "18371", "--stations", "8800")["setup"] == ["abc-sim", "realtime"]
    assert resume("--seeds", "2")["setup"] is None


@pytest.mark.parametrize(("preset", "clock"), [("abc-sim", "realtime"), ("real", "lockstep")])
def test_conflicting_setups_stop_before_report(tmp_path, resume, preset, clock):
    result = dict(status="complete", success=False, preset=preset, sim_clock=clock)
    (tmp_path / "bottles/seed-001.json").write_text(json.dumps(result))
    with pytest.raises(SystemExit, match=r"seed-001.json.*setup"):
        resume()
    assert (tmp_path / "report.json").read_text() == "previous report"


@pytest.mark.parametrize("clock", ["realtime", "lockstep"])
def test_trial_saved_during_worker_startup(tmp_path, resume, monkeypatch, clock):
    first = tmp_path / "bottles/seed-000.json"
    original = first.read_text()
    late = tmp_path / "bottles/seed-001.json"
    result = json.dumps(dict(status="complete", success=False, preset="abc-sim", sim_clock=clock))

    async def save_during_delay(delay):
        late.write_text(result)

    monkeypatch.setattr(suite.asyncio, "sleep", save_during_delay)
    monkeypatch.setattr(suite.websockets, "connect", lambda *a, **kw: pytest.fail("unexpected connection"))
    ports = ("--model", "18371", "--stations", "8800")
    if clock == "realtime":
        with pytest.raises(SystemExit, match=r"seed-001.json.*realtime.*lockstep"):
            resume(*ports)
        assert (tmp_path / "report.json").read_text() == "previous report"
    else:
        report = resume(*ports)
        assert report["setup"] == ["abc-sim", "lockstep"]
        assert (report["trials"], report["strict_percent"]) == (2, 50.0)
    assert first.read_text() == original
    assert late.read_text() == result


@pytest.mark.parametrize(
    "args",
    [
        (),
        ("--model", "18371"),
        ("--stations", "8800"),
        ("--model", "18371", "--stations", "8802-8800"),
        ("--model", "18372-18371", "--stations", "8800"),
    ],
)
def test_missing_trial_requires_ports(tmp_path, resume, args):
    with pytest.raises(SystemExit, match="--model.*--stations"):
        resume(*args)
    assert (tmp_path / "report.json").read_text() == "previous report"


def test_empty_selection_keeps_report(tmp_path, resume):
    with pytest.raises(SystemExit, match="no trials"):
        resume("--tasks", "no-such-task")
    assert (tmp_path / "report.json").read_text() == "previous report"


def test_new_station_conflict_is_not_saved_as_a_failed_trial(tmp_path, resume, monkeypatch):
    connect = MagicMock()
    hello = msgpack.packb({"preset": "abc-sim", "sim_clock": "realtime"})
    station = connect.return_value.__aenter__.return_value
    station.recv = AsyncMock(return_value=hello)
    monkeypatch.setattr(suite.websockets, "connect", connect)
    monkeypatch.setattr(suite.asyncio, "sleep", AsyncMock())

    with pytest.raises(SystemExit, match="8800.*realtime.*lockstep"):
        resume("--model", "18371", "--stations", "8800")
    station.recv.assert_awaited_once()
    assert not (tmp_path / "bottles/seed-001.json").exists()
    assert not (tmp_path / "errors.jsonl").exists()
    assert (tmp_path / "report.json").read_text() == "previous report"
