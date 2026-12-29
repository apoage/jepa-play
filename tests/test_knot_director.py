import json
import pytest
from tools import knot_director as d


def test_gates():
    def check(now=2000, latest="a", status="idle", paused=False, running=False, **history):
        return d.decide(now, {"turn":"a"}, history, latest, status, 0, paused, running)
    assert check() == "ready"
    assert check(60) == "settling"
    assert check(status="busy") == "stale-busy"
    assert check(500, status="busy") == "busy"
    assert check(latest="b") == check(paused=True) == check(status="aborted") == "paused-or-new-turn"
    assert check(running=True) == "director-active"
    assert check(tries=3) == "blocked-no-progress"
    assert check(next=3000) == "backoff"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for p in (d.STATE, d.LEDGER.parent, d.Path("orch/jobs"), d.Path("orch/tasks"), d.Path("orch/handbacks")):
        p.mkdir(parents=True)
    d.LEDGER.touch()


def test_completed_between_exits(repo, monkeypatch):
    path = d.Path("session")
    def append(event):
        with path.open("a") as f:
            print(json.dumps({"timestamp":event,"type":"event_msg","payload":{"type":event}}), file=f)
    append("task_complete")
    monkeypatch.setattr(d.time,"time",lambda: path.stat().st_mtime + 301)
    d.save("armed.json",dict(turn="a",offset=0,session=str(path),since=0))
    d.Path("orch/jobs/J790.exit").touch()
    snap = d.snapshot()
    assert snap["decision"] == "ready"
    d.save("history.json",dict(snap["history"], tries=3))
    assert d.snapshot()["decision"] == "blocked-no-progress"
    d.Path("orch/handbacks/J791.md").touch()
    assert d.snapshot()["decision"] == "ready"
    with d.lock("director.lock"):
        assert d.snapshot()["decision"] == "director-active"
    append("task_started")
    append("task_complete")
    assert d.snapshot()["decision"] == "paused-or-new-turn"


def test_dispatch_claim(repo,monkeypatch):
    p = d.Path("orch/tasks/J799-fixture.md")
    p.touch()
    monkeypatch.setattr(d.sp,"run",lambda *a,**kw: None)
    monkeypatch.setattr(d.sp,"call",lambda *a,**kw: 0)
    with d.lock("J799-fixture.lock"), pytest.raises(SystemExit,match="claimed"):
        d.dispatch("gpt",str(p))
    with pytest.raises(SystemExit) as ex:
        d.dispatch("gpt",str(p))
    assert ex.value.code == 0
    with pytest.raises(SystemExit,match="claimed"):
        d.dispatch("gpt",str(p))


def test_capacity_retry_and_completed_ledger(repo, monkeypatch):
    p = d.Path("orch/tasks/J799-fixture.md")
    p.touch()
    monkeypatch.setattr(d.sp, "run", lambda *a, **kw: None)

    def capacity(*a, **kw):
        assert kw["env"]["GPTM"] == "gpt-6.1-sol"
        return 75

    monkeypatch.setattr(d.sp, "call", capacity)
    with pytest.raises(SystemExit) as ex:
        d.dispatch("gpt", str(p))
    assert ex.value.code == 75
    assert not (d.STATE / "J799-fixture.claim").exists()
    d.LEDGER.write_text("| J799-fixture | gpt | RUNNING |")
    with pytest.raises(SystemExit, match="claimed"):
        d.dispatch("gpt", str(p))


def test_timer_simulated_wake_and_suite_completion(repo, monkeypatch):
    path = d.Path("session")
    path.write_text(json.dumps({"type": "event_msg", "payload": {"type": "task_complete"}}) + "\n")
    monkeypatch.setattr(d.time, "time", lambda: path.stat().st_mtime + 301)
    d.save("armed.json", dict(turn="x", offset=0, session=str(path), since=0,
                              suite_logs=["suite.log"]))
    calls = []
    monkeypatch.setattr(d.sp, "run", lambda argv, **kw: calls.append(argv))
    monkeypatch.setattr(d.sp, "call", lambda argv: calls.append(argv) or 0)
    d.main("tick")
    assert calls[-1][-1] == "knot-director.service"
    d.main("run")
    assert calls[-1][:3] == ["codex", "exec", "--ephemeral"]
    assert d.snapshot()["decision"] == "backoff"
    d.Path("suite.log").write_text("3500 passed, 12 skipped in 800.03s\n")
    assert d.snapshot()["decision"] == "ready"
    (d.STATE / "STOP").touch()
    d.main("tick")
    assert len(calls) == 3


def test_paused_during_resource_check(repo, monkeypatch):
    p = d.Path("orch/tasks/J799-fixture.md")
    p.touch()
    monkeypatch.setattr(d.sp, "run", lambda *a, **kw: (d.STATE / "STOP").touch())
    with pytest.raises(SystemExit, match="handoff"):
        d.dispatch("gpt", str(p))
    assert not (d.STATE / "J799-fixture.claim").exists()


def test_queued_pressure_does_not_claim_or_dispatch_twice(repo, monkeypatch):
    p = d.Path("orch/tasks/J799-fixture.md")
    p.touch()
    monkeypatch.setenv("KNOT_QUEUE", "1")
    waits, calls = [], []

    def headroom(*a, **kw):
        assert not (d.STATE / "J799-fixture.claim").exists()
        if not waits:
            raise d.sp.CalledProcessError(1, a)

    monkeypatch.setattr(d.time, "sleep", waits.append)
    monkeypatch.setattr(d.sp, "run", headroom)
    monkeypatch.setattr(d.sp, "call", lambda *a, **kw: calls.append(a) or 0)
    with pytest.raises(SystemExit) as ex:
        d.dispatch("gpt", str(p))
    assert ex.value.code == 0 and waits == [20] and len(calls) == 1


@pytest.mark.parametrize("rc", [0, 1])
def test_remote_exit_is_one_event_not_progress_or_a_busy_override(repo, monkeypatch, rc):
    path = d.Path("session")
    path.write_text(json.dumps({"type": "event_msg", "payload": {"type": "task_complete"}}) + "\n")
    monkeypatch.setattr(d.time, "time", lambda: path.stat().st_mtime + 301)
    remote = d.Path("j926.log")
    d.save("armed.json", dict(turn="x", offset=0, session=str(path), since=0,
                              suite_logs=[str(remote)]))
    d.save("history.json", dict(d.snapshot()["history"], tries=3))
    prefix = f"ro02: rc={rc} run=20261229-215021 out=.data/j926/result "
    remote.write_text("16 complete\n100 passed in 1.0s\n" + prefix)
    assert d.snapshot()["decision"] == "blocked-no-progress"
    remote.write_text(prefix + "(remote scratch removed)\n")
    with d.lock("director.lock"):
        assert d.snapshot()["decision"] == "director-active"
    ready = d.snapshot()
    assert ready["decision"] == "ready"
    d.save("history.json", dict(ready["history"], tries=3))
    assert d.snapshot()["decision"] == "blocked-no-progress"
    (d.STATE / "STOP").touch()
    assert d.snapshot()["decision"] == "paused-or-new-turn"
