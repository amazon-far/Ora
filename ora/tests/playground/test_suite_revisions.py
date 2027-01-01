"""Verify the abc-rigor revision and task selection recorded in the suite manifest."""

import asyncio
import json
import subprocess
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


def _git(cwd, *args):
    cmd = ["git", "-C", str(cwd), "-c", "user.email=t@t", "-c", "user.name=t", *args]
    subprocess.run(cmd, check=True, capture_output=True)
    if args[0] != "commit":
        return None
    out = subprocess.run(["git", "-C", str(cwd), "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    return out.stdout.strip()


def _repo(tmp_path, monkeypatch, submodule="empty"):
    root = tmp_path / "ora"
    sub = root / "ora/external/abc-rigor"
    sub.mkdir(parents=True)
    (root / "f").write_text("x")
    _git(root, "init", "-q")
    _git(root, "add", "f")
    ora_sha = _git(root, "commit", "-qm", "init")
    if submodule == "file":
        sub.rmdir()
        sub.write_text("not a checkout")
    monkeypatch.setattr(suite, "ROOT", root)
    return root, sub, ora_sha


def test_uninitialized_submodule_is_none_not_ora_head(tmp_path, monkeypatch):
    _, _, ora_sha = _repo(tmp_path, monkeypatch)
    rev = suite.revisions()
    assert rev["ora"] == ora_sha
    assert rev["abc_rigor"] is None
    assert rev["abc_rigor_pinned"] is None


def test_plain_file_without_gitlink_is_none(tmp_path, monkeypatch):
    _repo(tmp_path, monkeypatch, submodule="file")
    rev = suite.revisions()
    assert rev["abc_rigor"] is None
    assert rev["abc_rigor_pinned"] is None


def test_non_git_root_is_all_none(tmp_path, monkeypatch):
    root = tmp_path / "plain"
    (root / "ora/external/abc-rigor").mkdir(parents=True)
    monkeypatch.setattr(suite, "ROOT", root)
    assert suite.revisions() == {"ora": None, "abc_rigor_pinned": None, "abc_rigor": None}
