"""T-SREF's training-only plan, restart semantics and bounded scheduler."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import signal
import time

import pytest

from tools.ro02_p_plan import TUPLES

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/tsref_run.sh"
GOAL = ("G9 L-ref (OR1 Q10, Q12, Q13): the matched small reference of the L cohort at every P tuple, "
        "training-only; never scored on eval; the production tuple is chosen under notes/results/p-diagnostic-plan.md "
        "(sha256 aed604486d5311dba256d41626d32fb2d11f057446fd0903a8932774cfd61c2b)")


def run(env, *args):
    return subprocess.run(["bash", str(SCRIPT), *args], env=env, text=True, capture_output=True, timeout=90)


@pytest.fixture
def mocked(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    df = bindir / "df"
    df.write_text("#!/bin/bash\nprintf '%s\\n' \"$*\" >> \"$DF_ARGS\"\nprintf 'Avail\\n100000000000\\n'\n")
    df.chmod(0o755)
    smi = bindir / "nvidia-smi"
    smi.write_text("#!/bin/bash\nprintf '%s\\n' \"$*\" >> \"$SMI_ARGS\"\nprintf '75 %%, 1500 MiB\\n'\n")
    smi.chmod(0o755)
    trainer = bindir / "trainer"
    # Separate records avoid concurrent writes; atomic mkdir/rmdir measures active trainers.
    trainer.write_text('''#!/usr/bin/env python3
import json, os, pathlib, sys, time, signal, struct, zipfile
args = sys.argv[1:]
def flag(key): return args[args.index(key) + 1]
directory = pathlib.Path(flag("--ckpt-dir"))
directory.mkdir(parents=True, exist_ok=True)
with (directory / "calls.jsonl").open("a") as f: f.write(json.dumps(args) + "\\n")
active = pathlib.Path(os.environ["ACTIVE"])
slot = active / str(os.getpid())
slot.mkdir()
def terminate(signum, frame):
    (directory / "term").write_text(str(signum))
    sys.exit(0)
signal.signal(signal.SIGTERM, terminate)
(directory / "pid").write_text(str(os.getpid()))
if os.environ.get("WAIT_TERM"):
    while True: time.sleep(0.01)
started = time.monotonic()
try:
    count = len(list(active.iterdir()))
    (directory / "concurrency").write_text(str(count))
    time.sleep(1.0 if os.environ.get("SLOW") and flag("--seed") == "0" and flag("--loss") == "infonce" else 0.03)
    (directory / "config.json").write_text(json.dumps({"args": args}))
    if os.environ.get("FAIL") == flag("--seed"):
        sys.exit(7)
    if not os.environ.get("INCOMPLETE"):
        final = directory / f"ckpt_{int(flag('--steps')):08d}.npz"
        header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (1,), }\\n"
        with zipfile.ZipFile(final, "w") as archive:
            archive.writestr("p0.npy", b"\\x93NUMPY\\x01\\x00" + struct.pack("<H", len(header)) + header + struct.pack("<f", 1))
        final.with_suffix(".json").write_text(json.dumps({"step": int(flag("--steps"))}))
finally:
    (directory / "times.json").write_text(json.dumps([started, time.monotonic()]))
    slot.rmdir()
''')
    trainer.chmod(0o755)
    active = tmp_path / "active"
    active.mkdir()
    env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}", JEPA_MAIN=str(trainer),
               JEPA_PLAY_MAIN=str(tmp_path / "main"), TSREF_ROOT=str(tmp_path / "run"),
               TSREF_PAR="2", TSREF_SMOKE="0", ACTIVE=str(active),
               DF_ARGS=str(tmp_path / "df-args"), SMI_ARGS=str(tmp_path / "smi-args"), TSREF_PYTHON=sys.executable)
    return env, Path(env["TSREF_ROOT"]), df


def test_plan_and_flags(mocked):
    env, root, _ = mocked
    result = run(env, "--dry")
    assert result.returncode == 0, result.stderr
    assert not root.exists()
    lines = result.stdout.splitlines()
    chains = [line for line in lines if line.startswith("CHAIN ")]
    assert chains == [f"CHAIN seed{s}-{loss}" for s in range(5) for loss in ("infonce", "classes")]
    fits = [line for line in lines if line.startswith("FIT ")]
    commands = [shlex.split(line.removeprefix("COMMAND ")) for line in lines if line.startswith("COMMAND ")]
    expected = [(s, loss, t, rate, steps) for s in range(5) for loss in ("infonce", "classes")
                for t, (rate, steps) in enumerate(TUPLES, 1)]
    assert len(fits) == len(commands) == len(set(fits)) == 50
    for line, args, (seed, loss, tuple_id, rate, steps) in zip(fits, commands, expected):
        name = f"tsref-small-{loss}-r{rate}-n{steps}-s{seed}"
        assert line == f"FIT T{tuple_id} {name}"
        assert args[:3] == [env["JEPA_MAIN"], "-m", "experiments.train_core_scale"]
        flags = dict(zip(args[3:-1:2], args[4:-1:2]))
        assert flags == {
            "--corpus": f"{env['JEPA_PLAY_MAIN']}/.data/ladder-corpus/seed{seed}",
            "--preset": "none", "--width": "128", "--depth": "4", "--heads": "4",
            "--loss": loss, "--seed": str(seed), "--batch": "128", "--chunk": "200",
            "--thinking": "4", "--precision": "bf16", "--dropout": "0.1", "--temperature": "0.1",
            "--weight-decay": "0.05", "--ckpt-minutes": "10", "--keep-ckpts": "1",
            "--rate": rate, "--steps": str(steps), "--ckpt-dir": str(root / "ckpt" / name), "--goal-rule": GOAL,
        }
        assert args[-1] == "--fresh"


def test_fresh_resume_skip_and_scheduler(mocked):
    env, root, _ = mocked
    first = root / "ckpt/tsref-small-infonce-r0.001-n160000-s0"
    first.mkdir(parents=True)
    (first / "ckpt_00000200.npz").touch()
    (root / "logs").mkdir()
    previous_log = root / "logs" / f"{first.name}.log"
    previous_log.write_text("previous interrupted run\n")
    planned = run(env, "--dry")
    first_command = next(line for line in planned.stdout.splitlines() if line.startswith("COMMAND "))
    resumed_args = shlex.split(first_command.removeprefix("COMMAND "))[1:]
    result = run(env)
    assert result.returncode == 0, result.stdout + result.stderr
    calls = sorted(root.glob("ckpt/*/calls.jsonl"))
    assert len(calls) == 50
    for call in calls:
        args = json.loads(call.read_text())
        assert ("--fresh" in args) == (call.parent != first)
    assert json.loads((first / "calls.jsonl").read_text()) == resumed_args
    assert previous_log.read_text().startswith("previous interrupted run\nSTART ")
    counts = [int(p.read_text()) for p in root.glob("ckpt/*/concurrency")]
    assert max(counts) == 2
    assert len(list(root.glob("fit-configs/*.json"))) == 50
    assert (root / "README").read_text().startswith("Owner:")
    assert (root / "PLAN.txt").read_text().count("FIT ") == 50
    assert "75 %, 1500 MiB" in (root / "gpu.csv").read_text()
    assert "SUMMARY chains=10 failed=0" in result.stdout
    statuses = (root / "chain-status.tsv").read_text().splitlines()
    assert len([s for s in statuses if s.startswith("CHAIN ") and s.endswith("exit=0")]) == 10
    result = run(env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count(": finished") == 50
    assert all(len(p.read_text().splitlines()) == 1 for p in calls)


def test_disk_floor(mocked):
    env, root, df = mocked
    df.write_text("#!/bin/bash\nprintf 'Avail\\n59999999999\\n'\n")
    result = run(env)
    assert result.returncode != 0
    assert "REFUSED: disk floor" in result.stderr
    assert not list(root.glob("ckpt/*/calls.jsonl"))
    assert "SUMMARY chains=10 failed=10" in result.stdout


def test_scheduler_replenishes_without_waiting_for_other_chain(mocked):
    env, root, _ = mocked
    result = run(dict(env, SLOW="1"))
    assert result.returncode == 0, result.stderr
    next_started = json.loads((root / "ckpt/tsref-small-infonce-r0.001-n160000-s1/times.json").read_text())[0]
    slow_finished = json.loads((root / "ckpt/tsref-small-infonce-r0.0001-n160000-s0/times.json").read_text())[1]
    assert next_started < slow_finished


@pytest.mark.parametrize("extra", [{"FAIL": "0"}, {"INCOMPLETE": "1"}])
def test_chain_failures_are_reported_and_other_chains_run(mocked, extra):
    env, root, _ = mocked
    result = run(dict(env, **extra))
    assert result.returncode != 0
    if "FAIL" in extra:
        assert "CHAIN seed0-infonce exit=7" in result.stdout
        assert "SUMMARY chains=10 failed=2" in result.stdout
        assert len(list(root.glob("ckpt/*/calls.jsonl"))) == 42
    else:
        assert "unfinished fit" in result.stderr
        assert "SUMMARY chains=10 failed=10" in result.stdout


def test_smoke(mocked):
    env, root, _ = mocked
    result = run(dict(env, TSREF_SMOKE="1", TSREF_PAR="1"))
    assert result.returncode == 0, result.stderr
    calls = list(root.glob("ckpt/*/calls.jsonl"))
    assert len(calls) == 1
    args = json.loads(calls[0].read_text())
    for flag, value in (("--batch", "8"), ("--chunk", "100"), ("--steps", "200")):
        assert args[args.index(flag) + 1] == value
    assert (calls[0].parent / "ckpt_00000200.npz").exists()
    assert "SUMMARY chains=1 failed=0" in result.stdout


def test_duplicate_run_refused(mocked):
    import fcntl
    env, root, _ = mocked
    root.mkdir()
    with (root / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = run(env)
    assert result.returncode != 0
    assert "launcher already active" in result.stderr
    assert not (root / "PLAN.txt").exists()


def test_bash_syntax_and_invalid_parallelism(mocked):
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0
    env, root, _ = mocked
    for value in ("0", "-1", "oops"):
        assert run(dict(env, TSREF_PAR=value)).returncode == 2
    assert not root.exists()


@pytest.mark.parametrize("remnant", [None, ".hidden", "config.json", "other.npz"])
def test_fresh_requires_empty_directory(mocked, remnant):
    env, root, _ = mocked
    directory = root / "ckpt/tsref-small-infonce-r0.001-n160000-s0"
    directory.mkdir(parents=True)
    if remnant:
        (directory / remnant).touch()
    result = run(env, "--dry")
    assert result.returncode == 0
    command = next(line for line in result.stdout.splitlines() if line.startswith("COMMAND "))
    assert ("--fresh" in shlex.split(command)) == (remnant is None)


@pytest.mark.parametrize("damage", ["npz", "header", "sidecar", "config", "step"])
def test_invalid_final_stops_without_refit(mocked, damage):
    import zipfile
    env, root, _ = mocked
    env = dict(env, TSREF_SMOKE="1", TSREF_PAR="1")
    first = run(env)
    assert first.returncode == 0, first.stderr
    final = next(root.glob("ckpt/*/*.npz"))
    if damage == "npz":
        final.write_bytes(b"not a zip")
    elif damage == "header":
        with zipfile.ZipFile(final, "w") as archive:
            archive.writestr("p0.npy", b"not an NPY header")
    elif damage == "sidecar":
        final.with_suffix(".json").unlink()
    elif damage == "config":
        (final.parent / "config.json").unlink()
    else:
        final.with_suffix(".json").write_text('{"step": 199}')
    result = run(env)
    assert result.returncode != 0
    assert "INVALID" in result.stderr
    assert len((final.parent / "calls.jsonl").read_text().splitlines()) == 1
    assert "SUMMARY chains=1 failed=1" in result.stdout


@pytest.mark.parametrize("available,expected", [(61999999999, 1), (62000000000, 0)])
def test_disk_reservation_and_target_filesystem(mocked, available, expected):
    env, root, df = mocked
    df.write_text(f'#!/bin/bash\nprintf "%s\\n" "$*" >> "$DF_ARGS"\nprintf "Avail\\n{available}\\n"\n')
    result = run(dict(env, TSREF_SMOKE="1", TSREF_PAR="1"))
    assert result.returncode == expected, result.stderr
    assert Path(env["DF_ARGS"]).read_text().strip() == f"--output=avail -B1 {root}"


@pytest.mark.parametrize("override,expected", [(None, "3"), ("5", "5")])
def test_gpu_monitor_selects_gpu_and_appends_timestamped_runs(mocked, override, expected):
    import re
    env, root, _ = mocked
    env = dict(env, TSREF_SMOKE="1", TSREF_PAR="1", CUDA_VISIBLE_DEVICES="3,4")
    if override:
        env["TSREF_GPU_INDEX"] = override
    else:
        env.pop("TSREF_GPU_INDEX", None)
    for _ in range(2):
        result = run(env)
        assert result.returncode == 0, result.stderr
    samples = (root / "gpu.csv").read_text().splitlines()
    assert sum(line.startswith("RUN ") for line in samples) == 2
    assert sum(bool(re.match(r"\d{4}-\d\d-\d\dT.*75 %, 1500 MiB", line)) for line in samples) == 2
    assert all(line.startswith(f"-i {expected} ") for line in Path(env["SMI_ARGS"]).read_text().splitlines())


def test_gpu_monitor_failure_is_logged_and_nonfatal(mocked):
    env, root, _ = mocked
    smi = Path(env["PATH"].split(":")[0]) / "nvidia-smi"
    smi.write_text('#!/bin/bash\necho unavailable >&2\nexit 9\n')
    result = run(dict(env, TSREF_SMOKE="1", TSREF_PAR="1"))
    assert result.returncode == 0, result.stderr
    assert "NVIDIA_SMI_FAILED" in (root / "gpu.csv").read_text()
    assert "exit=9 unavailable" in (root / "gpu.csv").read_text()


def wait_until(predicate):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("mock lifecycle timed out")


def test_guard_accepts_real_numpy_checkpoint_headers(tmp_path):
    import numpy as np
    from tools.tsref_guard import validate_final
    final = tmp_path / "ckpt_00000200.npz"
    np.savez(final, p0=np.ones((2, 3), np.float32), o0=np.zeros((), np.float32))
    final.with_suffix(".json").write_text('{"step": 200}')
    (tmp_path / "config.json").write_text('{}')
    assert validate_final(final, 200) == 0
    assert validate_final(final, 199) == 1


def test_guard_refuses_exec_if_parent_already_died(tmp_path):
    sentinel = tmp_path / "executed"
    result = subprocess.run([sys.executable, "-B", str(ROOT / "tools/tsref_guard.py"),
                             "exec", "-1", "touch", str(sentinel)], timeout=10)
    assert result.returncode == 143
    assert not sentinel.exists()


@pytest.mark.parametrize("victim", ["chain", "launcher"])
def test_sigkill_parent_signals_trainer(mocked, victim):
    env, root, _ = mocked
    env = dict(env, TSREF_SMOKE="1", TSREF_PAR="1", WAIT_TERM="1")
    with (root.parent / "lifecycle.log").open("w") as log:
        process = subprocess.Popen(["bash", str(SCRIPT)], env=env, stdout=log, stderr=log,
                                   start_new_session=True)
        try:
            wait_until(lambda: bool(list(root.glob("ckpt/*/pid"))))
            pidfile = next(root.glob("ckpt/*/pid"))
            trainer = int(pidfile.read_text())
            # /proc is an independent observation of the actual exec'd trainer's parent.
            status = Path(f"/proc/{trainer}/status").read_text()
            chain = int(next(line.split()[1] for line in status.splitlines() if line.startswith("PPid:")))
            assert chain != process.pid
            os.kill(chain if victim == "chain" else process.pid, signal.SIGKILL)
            wait_until(lambda: (pidfile.parent / "term").exists())
            assert (pidfile.parent / "term").read_text() == str(signal.SIGTERM)
            process.wait(timeout=10)
            assert process.returncode == (1 if victim == "chain" else -signal.SIGKILL)
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            process.wait(timeout=10)
