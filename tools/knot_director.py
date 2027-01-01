"""Local director heartbeat. Run from the repository root. No model calls on ticks."""
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time

STATE = Path(".data/director")
LEDGER = Path("orch/ledger.md")
PROMPT = """Take exactly the one assignment below from research-tree.md.
Read that node, AGENTS.md including Owner permissions, then the named evidence
and local handoff. Follow AGENTS.md for review, publication, resources and data.
Check leases and job history. Never duplicate work or review your own build.
Keep the director lock with the supervisor. Respect STOP and newer owner turns.
Use the time required to finish this task, including its checks. Do not select
another task, edit the queue, rearm or change supervision. Report the result
and evidence in the ledger. End with a single line DONE followed by evidence,
or BLOCKED followed by the reason and what the owner needs to know. On an
approval refusal quote it exactly in your report and stop without a workaround.
"""
TREE = Path("research-tree.md")
QUEUE = Path("orch/tree-queue.tsv")
STALL_SECONDS = 12 * 3600
STALL_JOBS = 10


def next_task(skip):
    """Only explicit queued jobs on available nodes. Completed and blocked jobs are
    skipped; blocked ones stay listed in progress.json for the owner."""
    states = {}
    for line in TREE.read_text().splitlines():
        if line.startswith("| "):
            fields = [s.strip() for s in line.strip("|").split("|")]
            if len(fields) == 6 and fields[0] != "ID":
                node, question, state, needs = fields[:4]
                if node in states:
                    raise ValueError(f"duplicate node {node}")
                states[node] = (state, needs, question)
    for line in QUEUE.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        job, node, kind, brief = line.split("\t")
        if not re.fullmatch(r"J\d+", job) or kind not in ("research", "build", "test", "review") or not brief.strip():
            raise ValueError("invalid task line")
        if job in skip:
            continue
        if node not in states:
            raise ValueError(f"{job} has no tree node")
        state, needs, question = states[node]
        if state not in ("open", "unclear") or any(
            states.get(n.strip(), ("",))[0] != "works"
            for n in needs.split(",") if n.strip() not in ("", "—")
        ):
            raise ValueError(f"{job} cannot start on {node} ({state}, requires {needs})")
        return job, node, kind, question, brief
    raise ValueError("no remaining assignment in the tree queue")


def alert(message):
    """Persist the exact blocker locally. Desktop notifications carry no task data."""
    save("owner-alert.json", {"time": time.time(), "reason": message})
    print("Owner attention required. See .data/director/owner-alert.json", flush=True)
    try:
        sp.run(["notify-send", "Knot stopped", "See the local director owner-alert.json"],
               check=False, timeout=5)
    except (OSError, sp.TimeoutExpired):
        pass


def landing():
    return sp.check_output(["git", "rev-parse", "refs/heads/main"], text=True).strip()


def progress_gate(progress, now):
    """Hard stops only: a task that was interrupted, or a stop already recorded."""
    if progress.get("blocked"):
        return "stopped"
    if progress.get("running"):
        return "interrupted-task"


def stalled(progress, now):
    """No landing for long. Advisory (owner, 2026-12-31): tell the owner, keep going."""
    return progress.get("jobs", 0) >= STALL_JOBS or now - progress.get("since", now) >= STALL_SECONDS


def advance(progress, head, now):
    if head != progress.get("head"):
        progress.update(head=head, since=now, jobs=0)
    return progress


def block(progress, reason):
    progress["blocked"] = reason
    save("progress.json", progress)
    alert(reason)


def skip(progress, job, reason):
    """A blocked task is reported and set aside. Other ready work continues."""
    progress.pop("running", None)
    progress.setdefault("blocked_jobs", {})[job] = reason
    save("progress.json", progress)
    alert(reason)


def stall_notice(progress, now):
    """Tell the owner once per window that nothing landed, then keep going."""
    progress.update(since=now, jobs=0, stall_alerts=progress.get("stall_alerts", 0) + 1)
    save("progress.json", progress)
    alert("No landing in 12 hours or 10 jobs. Continuing with the next assignment.")


def run_task(progress):
    try:
        job, node, kind, question, brief = next_task(
            progress.get("completed", []) + list(progress.get("blocked_jobs", {})))
        if progress_gate(progress, time.time()):
            raise ValueError("check the interrupted task or the recorded stop")
        progress["running"] = job
        save("progress.json", progress)
        reply = STATE / f"{job}-{time.time_ns()}.txt"
        prompt = PROMPT + f"\n{job} {node} {kind}\n{question}\n{brief}"
        with (STATE / "last.log").open("a") as log:
            result = sp.run(["codex", "exec", "--ephemeral", "--approve-for-me", "-C",
                             os.getcwd(), "--output-last-message", str(reply), prompt],
                            stdout=log, stderr=sp.STDOUT, stdin=sp.DEVNULL,
                            timeout=STALL_SECONDS,
                            env=dict(os.environ, KNOT_AUTONOMOUS="1"))
        message = reply.read_text().strip() if reply.is_file() else ""
        if result.returncode or not message or not message.splitlines()[-1].startswith("DONE "):
            skip(progress, job, f"{job} exit {result.returncode}\n{message or 'Check last.log'}")
            return
        progress.pop("running")
        progress.setdefault("completed", []).append(job)
        progress["jobs"] = progress.get("jobs", 0) + 1
        now = time.time()
        advance(progress, landing(), now)
        if stalled(progress, now):
            stall_notice(progress, now)
        else:
            save("progress.json", progress)
    except sp.TimeoutExpired:
        block(progress, f"{progress.get('running')} reached the twelve-hour task limit. "
                        "Reconcile any leased work before resuming.")
    except (ValueError, OSError, sp.SubprocessError) as err:
        block(progress, str(err))


def save(name, value):
    path = STATE / name
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value) + "\n")
    tmp.replace(path)


def read(name, default):
    path = STATE / name
    return json.loads(path.read_text()) if path.exists() else default


def lock(name):
    handle = (STATE / name).open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def turn(path, offset=0, start=None):
    # Parse lifecycle metadata only. Ignore partial records, fail closed on rotation.
    with path.open("rb") as f:
        if path.stat().st_size < offset:
            raise ValueError("session truncated")
        f.seek(offset)
        status = "busy"
        for line in f:
            if not line.endswith(b"\n"):
                status = "busy"
                break
            if b'"event_msg"' not in line[:140]:
                continue
            if not any(t in line[:200] for t in (b'task_started', b'task_complete', b'turn_aborted')):
                continue
            row = json.loads(line)
            event = row["payload"]["type"]
            if event == "task_started":
                start, status = row["timestamp"], "busy"
            elif event == "task_complete":
                status = "idle"
            elif event == "turn_aborted":
                status = "aborted"
    return start, status


def decide(now, config, history, latest, status, changed, paused, running):
    if paused or latest != config["turn"] or status == "aborted":
        return "paused-or-new-turn"
    if running:
        return "director-active"
    if status != "idle":
        return "stale-busy" if now - changed > 1200 else "busy"
    if now < config.get("until", 0):
        return "scheduled-wait"
    if now - changed < 120:
        return "settling"
    if now < history.get("next", 0):
        return "backoff"
    return "ready"


def snapshot():
    cfg = read("armed.json", None)
    if not cfg:
        return {"decision": "disarmed", "stalled": False}
    session = Path(cfg["session"])
    latest, status = turn(session, cfg["offset"], cfg["turn"])
    now = time.time()
    # Observe both exits and handbacks, independent of append-only RUNNING rows.
    events = sorted(p.name for folder, pattern in (("jobs", "*.exit"), ("handbacks", "*.md"))
                    for p in (Path("orch") / folder).glob("J" + pattern)
                    if p.stat().st_mtime >= cfg["since"])
    # Watched completions may end the normal backoff, never a blocked task.
    for name in cfg.get("suite_logs", []):
        path = Path(name)
        if path.is_file() and not path.is_symlink() and path.stat().st_uid == os.getuid():
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 2048))
                tail = stream.read()
                if re.fullmatch(r"j[0-9]+[.]log", path.name):
                    # An exit wakes triage, even on failure. Never interpret log text as a command.
                    match = re.search(
                        rb"(?m)^ro02: rc=[0-9]+ run=[0-9]{8}-[0-9]{6} out=[^\r\n]+ "
                        rb"\(remote scratch removed\)\r?\n", tail)
                else:
                    match = re.search(rb"\d+ (?:failed|passed|errors?).* in [0-9.]+s", tail)
                if match:
                    events.append(path.name)
    mark = [LEDGER.stat().st_mtime_ns, events]
    history = read("history.json", {})
    if history.get("mark") != mark:
        history = {"mark": mark}
    guard = lock("director.lock")
    decision = decide(now, cfg, history, latest, status, session.stat().st_mtime,
                      (STATE / "STOP").exists(), guard is None)
    if guard:
        guard.close()
    stalled_now = False
    if decision in ("ready", "backoff"):
        progress = read("progress.json", {})
        decision = progress_gate(progress, now) or decision
        stalled_now = decision in ("ready", "backoff") and stalled(progress, now)
    return dict(decision=decision, stalled=stalled_now, time=now, history=history, session=status)


def dispatch(lane, brief):
    p = Path(brief)
    name = p.stem
    if not re.fullmatch(r"J\d+-[a-z0-9-]+", name) or p != Path("orch/tasks") / (name + ".md"):
        raise ValueError("expected canonical task file")
    if lane not in ("agy", "gpt") or not p.is_file() or p.is_symlink():
        raise ValueError("invalid lane or brief")
    guard = lock(name + ".lock")
    if not guard or (STATE / "STOP").exists() or (STATE / (name + ".claim")).exists() or any(
        Path(d, name + suffix).exists() for d, suffix in
        [("orch/jobs", ".exit"), ("orch/jobs", ".log"), ("orch/handbacks", ".md")]
    ) or f"| {name} |" in LEDGER.read_text():
        raise SystemExit("paused or already claimed")
    if lane == "agy":
        usage = sp.check_output(["agy", "usage"], text=True, timeout=30,
                                env=dict(os.environ, AGY_CLI_FORCE_FILE_TOKEN_STORAGE="1"))
        quota = next(int(s.split("\t")[2].strip("% ")) for s in usage.splitlines()
                     if "Weekly Limit Remaining" in s)
        if quota < 10:
            raise SystemExit("weekly quota guard")
    # A queue request covers transient CPU/IO pressure as well as worker slots.
    # Keep the per-job lock, but make no claim until headroom actually returns.
    attempts = 7 if os.getenv("KNOT_QUEUE") == "1" else 1
    for attempt in range(attempts):
        try:
            sp.run(["orch/terminus-ready", "light"], check=True, timeout=15)
            break
        except sp.CalledProcessError as err:
            if err.returncode != 1 or attempt + 1 == attempts:
                raise
            if (STATE / "STOP").exists():
                raise SystemExit("paused during resource check")
            time.sleep(20)
    if (STATE / "STOP").exists() or (
        os.getenv("KNOT_AUTONOMOUS") and snapshot()["decision"] != "director-active"
    ):
        raise SystemExit("director no longer owns this handoff")
    save(name + ".claim", {"pid": os.getpid(), "time": time.time()})
    rc = sp.call(["nice", "-n", "19", "taskset", "-c", "9", "orch/dispatch.sh", lane, str(p)],
                 env=dict(os.environ, GPTM="gpt-6.1-sol", GPTR="medium", WAIT=os.environ.get("KNOT_QUEUE", "0"), WCPU="50", WTHREADS="1", WNICE="19"))
    if rc == 75 and not Path("orch/jobs", name + ".log").exists():
        (STATE / (name + ".claim")).unlink()
    raise SystemExit(rc)


def main(cmd, *args):
    os.umask(0o077)
    STATE.mkdir(parents=True, exist_ok=True)
    if cmd == "dispatch":
        return dispatch(*args)
    if cmd == "arm":
        guard = lock("director.lock")
        if guard is None or (STATE / "STOP").exists():
            raise SystemExit("busy or paused")
        session, = (Path.home() / ".codex/sessions").rglob("*-" + os.environ["CODEX_THREAD_ID"] + ".jsonl")
        offset = session.stat().st_size
        start, status = turn(session)
        if not start or status != "busy" or not (STATE / "handoff.md").is_file():
            raise SystemExit("need live lead and handoff")
        logs = list(args[1:])
        if not all(re.fullmatch(r"/tmp/j[0-9]+(?:-full)?\.log", name) for name in logs):
            raise SystemExit("unexpected monitored log path")
        old = read("progress.json", {})
        if old.get("running"):
            raise SystemExit("reconcile the interrupted task with the owner before arming")
        save("progress.json", dict(head=landing(), since=time.time(), jobs=0,
                                   completed=old.get("completed", []),
                                   blocked_jobs=old.get("blocked_jobs", {})))
        save("armed.json", dict(session=str(session), offset=offset, turn=start, suite_logs=logs,
                                since=time.time() - 1800, until=time.time() + (int(args[0]) if args else 0)))
        save("history.json", {})
        return
    if cmd not in ("status", "tick", "run"):
        raise SystemExit("status | arm [delay_seconds [completion_log ...]] | tick | run | dispatch lane brief")
    state = snapshot()
    print(json.dumps(state), flush=True)
    if cmd == "tick":
        save("heartbeat.json", state)
        if state["decision"] == "interrupted-task" or state["stalled"]:
            guard = lock("director.lock")
            if guard:
                progress = read("progress.json", {})
                if progress_gate(progress, time.time()) == "interrupted-task":
                    block(progress, state["decision"] + " " + progress.get("running", ""))
                elif stalled(progress, time.time()):
                    stall_notice(progress, time.time())
        if state["decision"] == "ready":
            sp.run(["systemctl", "--user", "start", "--no-block", "knot-director.service"], check=True)
    elif cmd == "run" and state["decision"] == "ready":
        guard = lock("director.lock")
        if guard is None:
            return
        if snapshot()["decision"] != "director-active":
            return
        # A workstation veto is not a failed model attempt.
        if sp.call(["orch/terminus-ready", "light"]):
            print("resource-wait", flush=True)
            return
        hist = state["history"]
        hist["next"] = time.time() + 300
        save("history.json", hist)
        if snapshot()["decision"] != "director-active":
            return
        progress = read("progress.json", {})
        if reason := progress_gate(progress, time.time()):
            block(progress, reason)
            return
        if stalled(progress, time.time()):
            stall_notice(progress, time.time())
        run_task(progress)


if __name__ == "__main__":
    main(*sys.argv[1:])
