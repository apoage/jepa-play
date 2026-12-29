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
PROMPT = """Local Knot continuation under the owner's existing instructions only.
Read AGENTS.md, orch/RESEARCH.md top and latest checkpoint, ledger, compute queue,
latest handbacks and .data/director/handoff.md. Check tools/knot_director.py status
before mutations. If paused or interactive owner has resumed, yield. Respect all
resource limits, normal approval review and existing publication holds. No external
publication, installs, general deletion or changes to supervision. Within the time budget, keep
independent model lanes moving in parallel. Check actual availability and leases.
Queue ready work before verification, process returned reviews and prepare the
next experiment while jobs run. Record actual idle blockers. Avoid filler work.
Use tools/knot_director.py dispatch for new agent assignments only. For experiments
use existing leases directly, including orch-ro02 after the HOUSE-RULES checks.
The wrapper cleans its own run scratch. Preserve any dedicated recovery copy
until the return passes local hash and content verification. Only clean this
run's exact verified recovery files under HOUSE-RULES. Never duplicate a queued,
started or completed job. Record real progress, dependencies and next action in
orch/ledger.md and handoff.md, otherwise report blocker without touching ledger.
Do not wait for a finished job. Return within 10 minutes."""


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
    tries = history.get("tries", 0)
    if tries >= 3:
        return "blocked-no-progress"
    if now < history.get("next", 0):
        return "backoff"
    return "ready"


def snapshot():
    cfg = read("armed.json", None)
    if not cfg:
        return {"decision": "disarmed"}
    session = Path(cfg["session"])
    latest, status = turn(session, cfg["offset"], cfg["turn"])
    now = time.time()
    # Observe both exits and handbacks, independent of append-only RUNNING rows.
    events = sorted(p.name for folder, pattern in (("jobs", "*.exit"), ("handbacks", "*.md"))
                    for p in (Path("orch") / folder).glob("J" + pattern)
                    if p.stat().st_mtime >= cfg["since"])
    # Explicitly watched completions can outlive all three idle attempts.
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
        history = {"mark": mark, "tries": 0}
    guard = lock("director.lock")
    decision = decide(now, cfg, history, latest, status, session.stat().st_mtime,
                      (STATE / "STOP").exists(), guard is None)
    if guard:
        guard.close()
    return dict(decision=decision, time=now, history=history, session=status)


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
        session, = (Path.home() / ".codex/sessions").rglob("*-" + os.environ["CODEX_THREAD_ID"] + ".jsonl")
        offset = session.stat().st_size
        start, status = turn(session)
        if not start or status != "busy" or not (STATE / "handoff.md").is_file():
            raise SystemExit("need live lead and handoff")
        logs = list(args[1:])
        if not all(re.fullmatch(r"/tmp/j[0-9]+(?:-full)?\.log", name) for name in logs):
            raise SystemExit("unexpected monitored log path")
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
        hist["tries"] += 1
        hist["next"] = time.time() + 300 * 2 ** (hist["tries"] - 1)
        save("history.json", hist)
        if snapshot()["decision"] != "director-active":
            return
        with (STATE / "last.log").open("w") as log:
            sp.run(["codex", "exec", "--ephemeral", "--approve-for-me", "-C", os.getcwd(), PROMPT],
                   stdout=log, stderr=sp.STDOUT, stdin=sp.DEVNULL, check=True,
                   env=dict(os.environ, KNOT_AUTONOMOUS="1"))


if __name__ == "__main__":
    main(*sys.argv[1:])
