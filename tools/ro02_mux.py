"""Compile trusted extra jobs into a local P stage. Never launch their commands."""
import argparse
from collections import Counter
from graphlib import TopologicalSorter
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time

if __package__:
    from .ro02_p_plan import gate_check, gate_prefix
else:
    from ro02_p_plan import gate_check, gate_prefix


NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*')
DEVICE = re.compile(r'cpu|0|[1-9][0-9]*')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f'duplicate key {key}')
        result[key] = value
    return result


def check_part(part):
    require(NAME.fullmatch(part) and part != 'SHA256SUMS', f'unsafe input component: {part}')


def digest(path):
    """File SHA256, or SHA256 of sorted GNU-style relative file checksum lines."""
    require(not path.is_symlink(), f'symlink input: {path}')
    if path.is_file():
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    require(path.is_dir(), f'missing or nonregular input: {path}')
    records = []
    for root, dirs, files in path.walk(on_error=raise_error):
        for part in dirs + files:
            check_part(part)
        for part in files:
            file = root / part
            records.append((file.relative_to(path).as_posix(), digest(file)))
    require(records, f'empty input directory: {path}')
    return hashlib.sha256(''.join(f'{h}  {p}\n' for p, h in sorted(records)).encode()).hexdigest()


def raise_error(error):
    raise error


def stage_inputs(base, dest, inputs):
    for rel, expected in inputs.items():
        src = base
        for part in rel.split('/'):
            check_part(part)
            src /= part
            require(not src.is_symlink(), f'symlink input: {src}')
        target = dest / rel
        require(not target.is_relative_to(src), 'input contains stage')
        require(not target.exists(), f'overlapping input {rel}')
        require(digest(src) == expected, f'bad sha256: {rel}')
        target.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, target, symlinks=True)
        else:
            shutil.copy2(src, target)
        require(digest(target) == expected, f'staged sha256 mismatch: {rel}')


def filler(name):
    # One short shard only, even when the operator never sends a stop marker.
    return ('if [ ! -f out/.stop-filler ]; then timeout -k 2 10 nvidia-smi '
            '--query-gpu=timestamp,uuid,utilization.gpu,memory.used --format=csv,noheader '
            f'>> "$RO02_RUN/{name}.csv"; fi')


def split_gate(command):
    # Accept both the original TSV prefix and the planner's bounded form.
    match = re.match(r'until \[ -f out/\.go-([0-9]+-[0-9]+) \]; do '
                     r'(?:sleep [0-9]+|gate_start=[0-9]+; .*?sleep 1 \|\| exit 1); done && ', command)
    key, body = (match[1], command[match.end():]) if match else (None, command)
    require('out/.go-' not in body, 'expected a single leading gate prefix')
    return key, body


def admission(job, key, start, minutes):
    name, deps = job['name'], job['depends_on']
    status = 0 if job['on_miss'] == 'cancel' else 1
    def skip(reason):
        return f'echo "skip {name}: {reason}"; touch out/.cancel-{name} || exit 1; exit {status};'
    # Inspect ALL cancellations on every pass; a held first parent cannot hide a failed twin.
    checks = ''.join(f'if [ -f out/.cancel-{dep} ]; then {skip(dep + " not done")} fi; '
                     for dep in deps)
    if 'filler' in job:
        checks = f'if [ -f out/.stop-filler ]; then touch out/.cancel-{name}; exit $?; fi; ' + checks
    ready = ' && '.join(f'[ -f out/.done-{dep} ]' for dep in deps) or ':'
    if key:
        marker = f'out/.go-{key}'
        checks += f'if [ ! -f {marker} ]; then ' + gate_check(name, key, start, minutes) + 'fi; '
        ready = f'[ -f {marker} ] && ' + ready
    return (f'SECONDS=0; while :; do {checks}'
            f'if [ "$SECONDS" -ge {job["deadline_s"]} ]; then {skip("deadline")} fi; '
            f'{ready} && break; sleep 1 || exit 1; done; ')


def receipt(name, command):
    # A child shell isolates exit/exec in the payload. Keep the actual failure code.
    return (f'if {command}; then touch out/.done-{name}; '
            f'else rc=$?; touch out/.cancel-{name}; exit "$rc"; fi')


def compile_lines(spec, lines, gate_wait=240, start=None):
    if start is None:
        start = int(time.time())
    require(isinstance(spec, dict) and spec.keys() == {'budget', 'tasks'}, 'expected budget and tasks')
    budget, jobs = spec['budget'], spec['tasks']
    require(isinstance(budget, dict) and all(DEVICE.fullmatch(k) and type(v) is int and v >= 0
                                            for k, v in budget.items()), 'invalid budget')
    require(isinstance(jobs, list) and jobs, 'expected nonempty tasks')
    rows = [line.split('\t', 3) for line in lines]
    graph = {row[0]: [] for row in rows}
    counts = Counter(row[1] for row in rows)
    inputs = {}
    parents = set()
    required = {'name', 'device', 'inputs', 'depends_on', 'deadline_s', 'on_miss'}
    for job in jobs:
        require(isinstance(job, dict) and required <= job.keys() and
                job.keys() - required in ({'command'}, {'filler'}), 'invalid task fields')
        name, dev, deps = job['name'], job['device'], job['depends_on']
        require(isinstance(name, str) and NAME.fullmatch(name) and name != 'runner', 'invalid task name')
        require(name not in graph, f'duplicate task {name}')
        require(isinstance(dev, str) and DEVICE.fullmatch(dev), 'invalid device')
        require(isinstance(deps, list) and all(isinstance(d, str) for d in deps)
                and len(set(deps)) == len(deps), 'invalid depends_on')
        require(type(job['deadline_s']) is int and 0 <= job['deadline_s'] <= 2147483647, 'invalid deadline')
        require(job['on_miss'] in ('cancel', 'fail'), 'invalid on_miss')
        require(isinstance(job['inputs'], dict), 'invalid inputs')
        for rel, expected in job['inputs'].items():
            require(isinstance(expected, str) and re.fullmatch('[a-f0-9]{64}', expected), 'invalid sha256')
            require(inputs.setdefault(rel, expected) == expected, f'conflicting hashes: {rel}')
        if 'filler' in job:
            require(job['filler'] is True and dev == 'cpu', 'filler requires cpu and true')
        else:
            cmd = job['command']
            require(isinstance(cmd, str) and cmd.strip() and not re.search(r'[\x00-\x1f]', cmd), 'invalid command')
            require(not re.search(r'\$\{(?![A-Za-z_][A-Za-z0-9_]*\})', cmd), 'exp launcher expansion')
            require(subprocess.run(['bash', '-n'], input=cmd, text=True).returncode == 0, 'command does not parse')
        graph[name] = deps
        parents.update(deps)
        counts[dev] += 1
    require(parents <= graph.keys(), f'unknown dependency: {parents - graph.keys()}')
    TopologicalSorter(graph).prepare()  # raises CycleError (ValueError)
    for dev, count in counts.items():
        require(count <= budget.get(dev, 0), f'budget exceeded: {dev} needs {count} lines')
    for row in rows:
        key, body = split_gate(row[3])
        if row[0] in parents:
            body = 'mkdir -p out || exit 1; ' + receipt(row[0], 'bash -c ' + shlex.quote(body))
        row[3] = (gate_prefix(row[0], key, start, gate_wait) if key else '') + body
    for job in jobs:
        name = job['name']
        key, payload = split_gate(filler(name) if 'filler' in job else job['command'])
        cmd = ('mkdir -p out || exit 1; export XLA_PYTHON_CLIENT_PREALLOCATE=false; '
               + admission(job, key, start, gate_wait)
               + receipt(name, 'bash -e -o pipefail -c ' + shlex.quote(payload)))
        rows.append([name, job['device'], 'ckpt/extras/' + name, cmd])
    return ['\t'.join(row) for row in rows], inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path, nargs='?')
    parser.add_argument('stage', type=Path)
    parser.add_argument('--gate-wait', type=int, default=240)
    parser.add_argument('--stage-start', type=int, default=int(time.time()))
    args = parser.parse_args()
    try:
        tasks = args.stage / 'tasks.tsv'
        require(0 <= args.gate_wait <= 2147483647, 'invalid gate wait')
        lines = tasks.read_text().splitlines()
        if args.manifest:
            raw = args.manifest.read_bytes()
            lines, inputs = compile_lines(json.loads(raw, object_pairs_hook=unique), lines,
                                          args.gate_wait, args.stage_start)
            stage_inputs(args.manifest.resolve().parent, args.stage.resolve() / 'extras', inputs)
            (args.stage / 'extras.json').write_bytes(raw)
        else:  # Legacy --extra TSV, already checked for four fields and safe names.
            for i, line in enumerate(lines):
                name, dev, path, command = line.split('\t')
                key, body = split_gate(command)
                if key:
                    prefix = gate_prefix(name, key, args.stage_start, args.gate_wait)
                    lines[i] = '\t'.join([name, dev, path, prefix + body])
        tasks.write_text('\n'.join(lines) + '\n')
    except (ValueError, OSError, shutil.Error) as error:
        parser.error(f'REFUSED: {error}')


if __name__ == '__main__':
    main()
