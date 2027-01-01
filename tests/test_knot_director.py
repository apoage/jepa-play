import json
from unittest.mock import Mock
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
    assert d.stalled({"jobs": 10}, 2000) and not d.stalled({"jobs": 9}, 2000)
    assert d.progress_gate({"jobs": 10}, 2000) is None
    assert check(next=3000) == "backoff"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for p in (d.STATE, d.LEDGER.parent, d.Path("orch/jobs"), d.Path("orch/tasks"), d.Path("orch/handbacks")):
        p.mkdir(parents=True)
    d.LEDGER.touch()


@pytest.fixture
def tick_repo(repo, monkeypatch, tmp_path):
    monkeypatch.setattr(d, "STATE", tmp_path / ".data/director")
    run = Mock(return_value=d.sp.CompletedProcess([], 0))
    monkeypatch.setattr(d.sp, "run", run)
    return run


@pytest.fixture
def armed_tick(tick_repo, monkeypatch):
    path = d.Path("session")
    path.write_text(json.dumps({"type": "event_msg", "payload": {"type": "task_complete"}}) + "\n")
    monkeypatch.setattr(d.time, "time", lambda: path.stat().st_mtime + 301)
    d.save("armed.json", dict(turn="x", offset=0, session=str(path), since=0))
    return tick_repo


def test_tick_disarmed_heartbeat_and_no_side_effects(tick_repo, capsys):
    assert d.main("tick") is None  # CLI success: main's return is not an exit error.
    heartbeat = d.read("heartbeat.json", None)
    assert heartbeat["decision"] == "disarmed"
    assert heartbeat["stalled"] is False
    assert json.loads(capsys.readouterr().out) == heartbeat
    tick_repo.assert_not_called()
    assert not (d.STATE / "owner-alert.json").exists()
    assert not (d.STATE / "progress.json").exists()


def test_tick_ready_heartbeat_and_service_start(armed_tick):
    assert d.main("tick") is None
    heartbeat = d.read("heartbeat.json", None)
    assert heartbeat["decision"] == "ready" and heartbeat["stalled"] is False
    armed_tick.assert_called_once_with(
        ["systemctl", "--user", "start", "--no-block", "knot-director.service"], check=True)
    assert not (d.STATE / "owner-alert.json").exists()


def test_tick_stalled_backoff_notice_without_launch(armed_tick):
    state = d.snapshot()
    d.save("history.json", dict(state["history"], next=state["time"] + 300))
    d.save("progress.json", dict(jobs=d.STALL_JOBS, since=state["time"]))
    assert d.main("tick") is None
    heartbeat = d.read("heartbeat.json", None)
    assert heartbeat["decision"] == "backoff" and heartbeat["stalled"] is True
    assert d.read("owner-alert.json", {})["reason"] == (
        "No landing in 12 hours or 10 jobs. Continuing with the next assignment.")
    progress = d.read("progress.json", {})
    assert progress["jobs"] == 0 and progress["stall_alerts"] == 1
    armed_tick.assert_called_once_with(
        ["notify-send", "Knot stopped", "See the local director owner-alert.json"],
        check=False, timeout=5)


def test_tick_interrupted_task_blocks_without_launch(armed_tick):
    d.save("progress.json", dict(running="J999"))
    assert d.main("tick") is None
    heartbeat = d.read("heartbeat.json", None)
    assert heartbeat["decision"] == "interrupted-task" and heartbeat["stalled"] is False
    assert d.read("progress.json", {})["blocked"] == "interrupted-task J999"
    assert d.read("owner-alert.json", {})["reason"] == "interrupted-task J999"
    armed_tick.assert_called_once_with(
        ["notify-send", "Knot stopped", "See the local director owner-alert.json"],
        check=False, timeout=5)


def test_tick_malformed_armed_file_still_raises(tick_repo):
    (d.STATE / "armed.json").write_text("{broken")
    with pytest.raises(json.JSONDecodeError):
        d.main("tick")
    tick_repo.assert_not_called()
    assert not (d.STATE / "heartbeat.json").exists()
    assert not (d.STATE / "owner-alert.json").exists()


def test_tick_missing_session_still_raises(tick_repo):
    d.save("armed.json", dict(turn="x", offset=0, session="missing/session", since=0))
    with pytest.raises(FileNotFoundError):
        d.main("tick")
    tick_repo.assert_not_called()
    assert not (d.STATE / "heartbeat.json").exists()
    assert not (d.STATE / "owner-alert.json").exists()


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
    d.save("history.json",dict(snap["history"], next=snap["time"] + 300))
    assert d.snapshot()["decision"] == "backoff"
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
    d.TREE.write_text("| A1 | Test? | open | — | proof | scope |\n")
    d.QUEUE.write_text("J800\tA1\ttest\tcheck one artifact\nJ801\tA1\treview\texternal review\n")
    def run(argv, **kwargs):
        calls.append(argv)
        if argv[0] == "codex":
            d.Path(argv[argv.index("--output-last-message") + 1]).write_text("DONE evidence")
        return d.sp.CompletedProcess(argv, 0)
    monkeypatch.setattr(d.sp, "run", run)
    monkeypatch.setattr(d, "landing", lambda: "current")
    monkeypatch.setattr(d.sp, "call", lambda argv: calls.append(argv) or 0)
    d.main("tick")
    assert calls[-1][-1] == "knot-director.service"
    d.main("run")
    assert calls[-1][:3] == ["codex", "exec", "--ephemeral"]
    assert "J800 A1 test" in calls[-1][-1] and "J801" not in calls[-1][-1]
    assert d.read("progress.json", {})["completed"] == ["J800"]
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
    d.save("history.json", dict(d.snapshot()["history"], next=d.snapshot()["time"] + 300))
    prefix = f"ro02: rc={rc} run=20261229-215021 out=.data/j926/result "
    remote.write_text("16 complete\n100 passed in 1.0s\n" + prefix)
    assert d.snapshot()["decision"] == "backoff"
    remote.write_text(prefix + "(remote scratch removed)\n")
    with d.lock("director.lock"):
        assert d.snapshot()["decision"] == "director-active"
    ready = d.snapshot()
    assert ready["decision"] == "ready"
    d.save("history.json", dict(ready["history"], next=ready["time"] + 300))
    assert d.snapshot()["decision"] == "backoff"
    (d.STATE / "STOP").touch()
    assert d.snapshot()["decision"] == "paused-or-new-turn"


def test_tree_gate_and_single_assignment(repo):
    d.TREE.write_text("| A1 | Test? | works | — | link | host |\n"
                      "| A2 | First? | open | A1 | link | host |\n"
                      "| A3 | Second? | locked | A2 | link | host |\n")
    d.QUEUE.write_text("J811\tA2\tbuild\tdo one thing\nJ812\tA3\treview\tcheck\n")
    assert d.next_task([])[:3] == ("J811", "A2", "build")
    with pytest.raises(ValueError, match="cannot start"):
        d.next_task(["J811"])
    d.QUEUE.write_text("J813\tZ9\ttest\tmissing\n")
    with pytest.raises(ValueError, match="no tree node"):
        d.next_task([])


def test_landing_limit_cannot_be_reset_by_ledger(repo):
    progress = {"head": "abc", "since": 100, "jobs": 9}
    d.LEDGER.write_text("new report")
    assert not d.stalled(d.advance(progress, "abc", 1000), 43299)
    assert d.stalled(progress, 43300)
    progress["jobs"] += 1
    assert d.stalled(progress, 120)
    assert not d.stalled(d.advance(progress, "def", 43301), 43302)
    assert progress["jobs"] == 0


def test_blocker_is_reported_and_set_aside(repo, monkeypatch):
    d.TREE.write_text("| B1 | Does it work? | open | — | link | host |\n"
                      "| B2 | Next? | open | — | link | host |\n")
    d.QUEUE.write_text("J900\tB1\tbuild\ttask\nJ901\tB2\ttest\tcheck\n")
    alerts, prompts = [], []

    def run(argv, **kwargs):
        prompts.append(argv[-1])
        last = "DONE verified" if "J901" in argv[-1] else "BLOCKED missing input"
        d.Path(argv[argv.index("--output-last-message") + 1]).write_text(last)
        return d.sp.CompletedProcess(argv, 0)

    monkeypatch.setattr(d, "landing", lambda: "same")
    monkeypatch.setattr(d, "alert", alerts.append)
    monkeypatch.setattr(d.sp, "run", run)
    d.run_task({})
    progress = d.read("progress.json", {})
    assert len(alerts) == 1 and "missing input" in alerts[0]
    assert list(progress["blocked_jobs"]) == ["J900"] and not progress.get("blocked")
    assert d.progress_gate(progress, 0) is None
    d.run_task(progress)
    progress = d.read("progress.json", {})
    assert len(alerts) == 1 and progress["completed"] == ["J901"]
    assert "J901 B2" in prompts[1] and "J900" not in prompts[1]
    assert d.progress_gate({"running": "J9"}, 0) == "interrupted-task"
    assert d.progress_gate({"blocked": "reconciled later"}, 0) == "stopped"


def test_tenth_return_without_landing(repo, monkeypatch):
    d.TREE.write_text("| D3 | Can it? | open | — | link | host |\n"
                      "| D4 | Then? | open | — | link | host |\n")
    d.QUEUE.write_text("J930\tD3\ttest\tcheck\nJ931\tD4\ttest\tcheck\n")
    alerts = []

    def run(argv, **kwargs):
        assert kwargs["timeout"] == d.STALL_SECONDS
        d.Path(argv[argv.index("--output-last-message") + 1]).write_text("DONE verified")
        return d.sp.CompletedProcess(argv, 0)

    monkeypatch.setattr(d, "landing", lambda: "same")
    monkeypatch.setattr(d, "alert", alerts.append)
    monkeypatch.setattr(d.sp, "run", run)
    d.run_task(dict(jobs=9, head="same", since=d.time.time()))
    progress = d.read("progress.json", {})
    assert alerts == ["No landing in 12 hours or 10 jobs. Continuing with the next assignment."]
    assert progress["jobs"] == 0 and progress["stall_alerts"] == 1
    assert progress["completed"] == ["J930"]
    assert d.progress_gate(progress, d.time.time()) is None and not d.stalled(progress, d.time.time())
    d.run_task(progress)
    assert len(alerts) == 1
    assert d.read("progress.json", {})["completed"] == ["J930", "J931"]


def test_tick_reports_a_stall_and_still_schedules(repo, monkeypatch):
    path = d.Path("session")
    path.write_text(json.dumps({"type": "event_msg", "payload": {"type": "task_complete"}}) + "\n")
    monkeypatch.setattr(d.time, "time", lambda: path.stat().st_mtime + 301)
    d.save("armed.json", dict(turn="x", offset=0, session=str(path), since=0))
    d.save("progress.json", dict(jobs=0, head="abc", since=0))
    alerts, calls = [], []
    monkeypatch.setattr(d, "alert", alerts.append)
    monkeypatch.setattr(d.sp, "run", lambda argv, **kwargs: calls.append(argv))
    state = d.snapshot()
    assert state["decision"] == "ready" and state["stalled"]
    d.main("tick")
    assert alerts == ["No landing in 12 hours or 10 jobs. Continuing with the next assignment."]
    assert calls[-1][-1] == "knot-director.service"
    assert not d.stalled(d.read("progress.json", {}), d.time.time())
