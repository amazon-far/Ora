"""Verify the abc-rigor revision and task selection recorded in the suite manifest."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from ora.playground import suite

pytestmark = pytest.mark.cpu


def make(tmp_path, monkeypatch, have):
    cfg = tmp_path / "s.json"
    cfg.write_text(json.dumps({"tasks": [], "seeds": [], "abc_rigor": "254140d8"}))
    monkeypatch.setattr(suite, "revisions", lambda: {"ora": None, "abc_rigor_pinned": None, "abc_rigor": have})
    return suite.Suite(SimpleNamespace(suite=str(cfg), out=str(tmp_path), record=None))


def test_matching_commit_runs(tmp_path, monkeypatch):
    make(tmp_path, monkeypatch, "254140d84269579b9fda112be17b36b846449931").check_revisions()


def test_other_commit_stops(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="254140d8"):
        make(tmp_path, monkeypatch, "89b9f657aaaa").check_revisions()


def test_no_checkout_warns(tmp_path, monkeypatch, capsys):
    make(tmp_path, monkeypatch, None).check_revisions()
    assert "cannot check abc-rigor" in capsys.readouterr().out


def test_resume_checks_only_selected_results(tmp_path, monkeypatch):
    run = make(tmp_path, monkeypatch, "254140d84269579b9fda112be17b36b846449931")
    run.cfg.update(tasks=["bottles"], seeds=[0, 1, 2])
    run.a = SimpleNamespace(**vars(run.a), tasks="", seeds="0,1", stations="8800", model="18371")
    monkeypatch.setattr(suite.random, "uniform", lambda lo, hi: 0)  # no worker startup delay
    task = tmp_path / "bottles"
    task.mkdir()
    for seed, rev in [(0, run.rev["abc_rigor"]), (2, "89b9f657aaaa")]:
        result = {"status": "complete", "success": True, "revisions": {"abc_rigor": rev}}
        (task / f"seed-{seed:03d}.json").write_text(json.dumps(result))
    (task / "seed-001.json").write_text(json.dumps({"status": "error", "error": "station failed"}))

    asyncio.run(run.main())
    report = (tmp_path / "report.json").read_text()
    assert json.loads(report)["strict_percent"] == 50.0

    run.a.seeds = None
    with pytest.raises(SystemExit, match=r"seed-002.json.*89b9f657.*254140d8.*fresh output directory"):
        asyncio.run(run.main())
    assert (tmp_path / "report.json").read_text() == report


@pytest.mark.parametrize(("name", "count"), [("v1", 62), ("games_v4", 4), ("puzzles_v1", 9)])
def test_named_reasoning_suite(name, count):
    from ora.sim.abc.tasks.reasoning_pnp.suites import suite_names

    abc = suite.load_suite("abc_crank")
    cfg = suite.load_suite(name)
    assert len(cfg["tasks"]) == count
    assert cfg["tasks"] == sorted(suite_names(name))
    assert cfg["abc_rigor"] == abc["abc_rigor"]
    assert cfg["station"] == "abc_crank"
    assert cfg["seeds"] == list(range(20))
    assert cfg["policy_seed_base"] == 10000
    assert cfg["num_chunks"] == 1152
