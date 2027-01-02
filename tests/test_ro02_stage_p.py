"""Frozen P matrix and local-only staging checks."""
import hashlib
import os
from pathlib import Path
import subprocess
import re

from tools import ro02_p_plan as p

ROOT = Path(__file__).resolve().parents[1]
MAIN = Path(os.environ.get("JEPA_PLAY_MAIN", ROOT))
CORPUS = Path(os.environ.get("P_LADDER_CORPUS", MAIN / ".data/ladder-corpus/seed0"))


def test_matrix_and_tasks():
    p.verify_freeze()
    names = p.fit_list("A") + p.fit_list("B")
    assert len(names) == len(set(names)) == 15
    assert p.TUPLES == (("0.001", 160000), ("0.0003", 80000), ("0.0001", 80000), ("0.0003", 160000), ("0.0001", 160000))
    assert [len(queue) for _, _, queue in p.QUEUES["A"]] == [5, 2, 6]
    assert [gpu for _, gpu, _ in p.QUEUES["A"]] == [0, 1, 2]
    assert [gpu for _, gpu, _ in p.QUEUES["B"]] == [1]
    for line in p.task_lines("A") + p.task_lines("B"):
        name, gpu, ckpt, cmd = line.split("\t")
        assert ckpt == "ckpt/p"
        assert p.README in cmd and p.GOAL_RULE in cmd
        assert subprocess.run(["bash", "-n"], input=cmd, text=True).returncode == 0
        for flag in ("--batch 128", "--chunk 200", "--thinking 4", "--precision bf16", "--dropout 0.1", "--temperature 0.1", "--weight-decay 0.05", "--ckpt-minutes 10", "--keep-ckpts 1", '--fresh', 'ckpt_*.npz', ' $fresh || exit $?'):
            assert cmd.count(flag) == cmd.count("-m experiments.train_core_scale")
        assert " && " in cmd and "424000000000" in cmd


def test_stage(tmp_path, stage_call_a):
    env = dict(os.environ, JEPA_PLAY_MAIN=str(MAIN), P_STAGE_ROOT=str(tmp_path), P_LADDER_CORPUS=str(CORPUS))
    for call in "AB":
        subprocess.run(["bash", str(ROOT / "tools/ro02_stage_p.sh"), "p-dry", call], cwd=ROOT, env=env, check=True)
        stage = tmp_path / "p-dry" / f"stage-{call}"
        assert (stage / "orch/ro02-job.sh").is_file()
        assert (stage / "experiments/train_core_scale.py").is_file()
        assert (stage / "jepa_play/core_scale.py").is_file()
        assert (stage / "git-head.txt").is_file()
        assert (stage / "corpus/seed0/train.npz").exists() == (call == "A")
        assert (stage / "tasks.tsv").read_text().splitlines() == p.task_lines(call)
        subprocess.run(["sha256sum", "-c", "SHA256SUMS"], cwd=stage, check=True, stdout=subprocess.DEVNULL)
        listed = {line.split("  ", 1)[1] for line in (stage / "SHA256SUMS").read_text().splitlines()}
        actual = {"./" + str(path.relative_to(stage)) for path in stage.rglob("*") if path.is_file() and path.name != "SHA256SUMS"}
        assert listed == actual
        for relative, expected in p.SOURCE_HASHES.items():
            assert hashlib.sha256((stage / relative).read_bytes()).hexdigest() == expected


def test_task_lines_survive_the_exp_launcher():
    # exp runs the line through systemd-run, which replaces ${...} of anything but a plain name with nothing.
    import re
    for call in ("A", "B"):
        for line in p.task_lines(call):
            command = line.split("\t", 3)[3]
            assert not re.search(r"\$\{(?![A-Za-z_][A-Za-z0-9_]*\})", command), command[:200]
            assert "${fresh[@]}" not in command and "${#" not in command


def test_fresh_resume_skip_and_floor(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    df = bindir / "df"
    df.write_text("#!/bin/bash\nprintf 'Avail\\n500000000000\\n'\n")
    df.chmod(0o755)
    mock = bindir / "trainer"
    mock.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$ARGS"\nmkdir -p "$FIT"\nprintf "{}\\n" > "$FIT/config.json"\n')
    mock.chmod(0o755)
    name = p.fit_name("pl", 0)
    fit = tmp_path / "ckpt" / name
    (tmp_path / "out/fit-configs").mkdir(parents=True)
    args = tmp_path / "args"
    env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}", RO02_CKPT=str(tmp_path / "ckpt"),
               JEPA_MAIN=str(mock), FIT=str(fit), ARGS=str(args))
    def run():
        return subprocess.run(["bash", "-c", p.fit_command("pl", 0)], cwd=tmp_path, env=env)
    assert run().returncode == 0
    assert "--fresh" in args.read_text().splitlines()
    (fit / "ckpt_00000200.npz").touch()
    assert run().returncode == 0
    assert "--fresh" not in args.read_text().splitlines()
    args.unlink()
    (fit / "ckpt_00160000.npz").touch()
    assert run().returncode == 0 and not args.exists()
    df.write_text("#!/bin/bash\nprintf 'Avail\\n423999999999\\n'\n")
    assert run().returncode != 0 and not args.exists()


def test_default_matches_original_git_version(tmp_path):
    original = (ROOT / 'tests/fixtures/p-plan-1dbf5f9.py.txt').read_text()
    # Execute the old module in place conceptually: its ROOT points at this checkout.
    old = tmp_path / 'old.py'
    old.write_text(original.replace('Path(__file__).resolve().parents[1]', f'Path({str(ROOT)!r})'))
    for call in 'AB':
        expected = subprocess.check_output([os.sys.executable, str(old), call], cwd=ROOT)
        actual = subprocess.check_output([os.sys.executable, str(ROOT / 'tools/ro02_p_plan.py'), call], cwd=ROOT)
        assert actual == expected


def test_parallel_layouts():
    for call in 'AB':
        for par, gated, share in ((2, 0, False), (1, 1, False), (2, 1, False), (2, 1, True), (1, 4, True)):
            lines = p.task_lines(call, par, gated, share)
            assert len(lines) <= len(p.QUEUES[call]) * (par + gated)
            commands = [line.split('\t', 3)[3] for line in lines]
            for name in p.fit_list(call):
                assert sum(cmd.count('echo "skip ' + name + ': finished"') for cmd in commands) == 1
            assert sum(cmd.count('-m experiments.train_core_scale') for cmd in commands) == len(p.fit_list(call))
            for line, cmd in zip(lines, commands):
                name, gpu, _, _ = line.split('\t', 3)
                if '-g' in name:
                    assert cmd.startswith(f'until [ -f out/.go-{gpu}-{name.rsplit("-g", 1)[1]} ]; do gate_start=')
                    assert 'now=$(date +%s)' in cmd and 'not opened within 240 min' in cmd
                    assert '-m experiments.train_core_scale' in cmd
                assert not re.search(r'\$\{(?![A-Za-z_][A-Za-z0-9_]*\})', cmd)
                assert subprocess.run(['bash', '-n'], input=cmd, text=True).returncode == 0
    assert len(p.task_lines('A', 2)) == 6
    assert len(p.fit_list('A') + p.fit_list('B')) == 15
    assert p.task_lines('A', 2, 1, True) != p.task_lines('A', 2, 1, False)
    assert len(p.task_lines('B', 2, 1)) == 2


def test_gate_inventory(tmp_path, stage_call_a):
    env = dict(os.environ, JEPA_PLAY_MAIN=str(MAIN), P_STAGE_ROOT=str(tmp_path), P_LADDER_CORPUS=str(CORPUS))
    for call, share in [('A', False), ('A', True), ('B', False)]:
        run = f'gate-{call}-{share}'
        args = ['bash', str(ROOT / 'tools/ro02_stage_p.sh'), run, call, '--par', '2', '--gated', '1']
        if share:
            args.append('--share')
        result = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True, check=True)
        stage = tmp_path / run / f'stage-{call}'
        entries = []
        for line in (stage / 'tasks.tsv').read_text().splitlines():
            name, gpu, _, cmd = line.split('\t', 3)
            match = re.match(r'until \[ -f out/\.go-(\d+-\d+) \]; do gate_start=\d+;', cmd)
            if match:
                entries.append(f'{match.group(1)}({name}:{cmd.count("-m experiments.train_core_scale")})')
        expected = 'GATES:' + ''.join(' ' + entry for entry in entries) + '\n'
        expected += 'open every gate with: touch out/.go-<card>-<k> (wrapper scratch) or '
        expected += ('unopened lines cancel after 240 min from staging\n' if entries else 'the runner waits until the cutoff\n')
        assert (stage / 'GATES.txt').read_text() == expected
        assert result.stdout.endswith(expected)
        subprocess.run(['sha256sum', '-c', 'SHA256SUMS'], cwd=stage, check=True, stdout=subprocess.DEVNULL)


def test_legacy_gate_wait(tmp_path, stage_runner):
    extra = tmp_path / 'gate.tsv'
    extra.write_text('other\tcpu\t.\tuntil [ -f out/.go-3-1 ]; do sleep 30; done && touch ran\n')
    env = dict(os.environ, JEPA_PLAY_MAIN=str(MAIN), P_STAGE_ROOT=str(tmp_path))
    args = ['bash', 'tools/ro02_stage_p.sh', 'dry', 'B', '--gated', '1', '--extra', str(extra), '--gate-wait']
    for bad in ['-1', '0.5', '']:
        assert subprocess.run(args + [bad], cwd=ROOT, env=env).returncode != 0
    subprocess.run(args + ['0'], cwd=ROOT, env=env, check=True)
    stage = tmp_path / 'dry/stage-B'
    for line in (stage / 'tasks.tsv').read_text().splitlines()[1:]:
        name, _, _, cmd = line.split('\t')
        subprocess.run(['bash', '-c', cmd], cwd=stage, check=True, timeout=3)
        assert (stage / f'out/.cancel-{name}').exists()
    assert not (stage / 'ran').exists()


def test_extra_tasks_and_rejections(tmp_path, stage_runner):
    env = dict(os.environ, JEPA_PLAY_MAIN=str(MAIN), P_STAGE_ROOT=str(tmp_path), P_LADDER_CORPUS=str(CORPUS))
    extra = tmp_path / 'extra.tsv'
    def stage(run, text):
        extra.write_text(text)
        return subprocess.run(['bash', str(ROOT / 'tools/ro02_stage_p.sh'), run, 'B', '--par', '2', '--gated', '1', '--extra', str(extra)], cwd=ROOT, env=env, capture_output=True, text=True)
    good = 'other\tcpu\t.\tprintf hello'
    assert stage('good', good).returncode == 0
    path = tmp_path / 'good/stage-B'
    assert (path / 'tasks.tsv').read_text().splitlines()[-1] == good
    assert subprocess.run(['sha256sum', '-c', 'SHA256SUMS'], cwd=path, stdout=subprocess.DEVNULL).returncode == 0
    for run, text in [('bad', 'bad\t0\t.\tif then'), ('duplicate', 'p-w64-b-1\t0\t.\ttrue'),
                      ('expansion', 'other\t0\t.\techo ${foo:-bar}'), ('malformed', 'bad\t0\ttrue')]:
        result = stage(run, text)
        assert result.returncode != 0, (run, result.stdout, result.stderr)


def test_mixed_stage_drain_matches_emitted_gates(tmp_path, stage_call_a):
    extra = tmp_path / 'extra.tsv'
    extra.write_text('other\tcpu\t.\ttrue\n')
    env = dict(os.environ, JEPA_PLAY_MAIN=str(MAIN), P_STAGE_ROOT=str(tmp_path), P_LADDER_CORPUS=str(CORPUS))
    for call in 'AB':
        subprocess.run(['bash', str(ROOT / 'tools/ro02_stage_p.sh'), 'drain', call,
                        '--par', '2', '--gated', '1', '--extra', str(extra)],
                       cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL)
        stage = tmp_path / 'drain' / f'stage-{call}'
        gates = set(re.findall(r'out/\.go-\d+-\d+', (stage / 'tasks.tsv').read_text()))
        result = subprocess.run(['bash', 'DRAIN.sh'], cwd=stage, check=True,
                                capture_output=True, text=True)
        assert set(result.stdout.splitlines()) == gates
        assert {str(p.relative_to(stage)) for p in (stage / 'out').glob('.go-*')} == gates
    assert gates == set()  # Call B's two fits do not emit an empty gated slot.
