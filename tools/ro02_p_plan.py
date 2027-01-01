#!/usr/bin/env python3
"""Frozen, training-only OR1 P task matrix; emits ro02-job tasks.tsv."""
import argparse
import ast
import hashlib
from pathlib import Path
import shlex
import time

ROOT = Path(__file__).resolve().parents[1]
NOTE = ROOT / "notes/results/p-diagnostic-plan.md"
NOTE_SHA256 = "aed604486d5311dba256d41626d32fb2d11f057446fd0903a8932774cfd61c2b"
SOURCE_HASHES = {
    "experiments/train_core_scale.py": "1870e491bfaa190b4c27d3e76b298d616da0052ed5335d4f2ab03ea21978bd1a",
    "jepa_play/core_scale.py": "588d01f4c0b0fe93d99a9797ad5de10c9a58c88f4dfb9681a9f7585c4aff1963",
}
TUPLES = (("0.001", 160000), ("0.0003", 80000), ("0.0001", 80000),
          ("0.0003", 160000), ("0.0001", 160000))
LANES = {
    "pl": ("s64m", "corpus/seed0", 0),
    "pw64": ("s64m", "/media/docker/work/jepa-play/world-v2/full-101", 101),
    "pw16": ("s16m", "/media/docker/work/jepa-play/world-v2/full-101", 101),
}
QUEUES = {
    "A": (("p-l", 0, tuple(("pl", i) for i in range(5))),
          ("p-w64-a", 1, tuple(("pw64", i) for i in range(2))),
          ("p-w16-w64", 2, tuple(("pw16", i) for i in range(5)) + (("pw64", 2),))),
    "B": (("p-w64-b", 1, (("pw64", 3), ("pw64", 4))),),
}
README = "kentino (lukas hermes orchestrators) · OR1 P training-only diagnostic logs and checkpoints · delete only when owner authorizes removal"
GOAL_RULE = ("OR1 P diagnostic, G9: training-only; never scored on eval; the selection rule is frozen in "
             f"notes/results/p-diagnostic-plan.md (sha256 {NOTE_SHA256}) before any trace is compared.")


def verify_freeze():
    for path, expected in [(NOTE, NOTE_SHA256), *((ROOT / p, h) for p, h in SOURCE_HASHES.items())]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"frozen hash mismatch: {path}")
    tree = ast.parse((ROOT / "jepa_play/core_scale.py").read_text())
    presets = next(ast.literal_eval(node.value) for node in tree.body
                   if isinstance(node, ast.Assign) and any(
                       isinstance(target, ast.Name) and target.id == "PRESETS" for target in node.targets))
    if not {lane[0] for lane in LANES.values()} <= presets.keys():
        raise ValueError("required preset missing")


def fit_name(lane, index):
    rate, steps = TUPLES[index]
    return f"{lane}-{LANES[lane][0]}-infonce-r{rate}-n{steps}"


def fit_list(call):
    return [fit_name(lane, i) for _, _, queue in QUEUES[call] for lane, i in queue]


def fit_command(lane, index):
    preset, corpus, seed = LANES[lane]
    rate, steps = TUPLES[index]
    name = fit_name(lane, index)
    directory = f'$RO02_CKPT/{name}'
    # A completed checkpoint is skipped. Any other checkpoint resumes without --fresh.
    return (f'{{ [ "$(df --output=avail -B1 /media/docker | tail -n 1)" -ge 424000000000 ] || '
            f'{{ echo "REFUSED: disk floor" >&2; exit 1; }}; '
            f'if [ -f "{directory}/ckpt_{steps:08d}.npz" ]; then echo "skip {name}: finished"; '
            f'else fresh=--fresh; if ls -- "{directory}"/ckpt_*.npz >/dev/null 2>&1; then fresh=; fi; '
            # $fresh, never "${fresh[@]}": the exp launcher hands the task line to systemd-run, which blanks every
            # ${...} that is not a plain name before bash sees it (RO02, 1 January 2027, 21:50: the first launch died on it).
            f'"$JEPA_MAIN" -m experiments.train_core_scale --corpus {shlex.quote(corpus)} '
            f'--preset {preset} --loss infonce --seed {seed} --batch 128 --chunk 200 --thinking 4 '
            f'--precision bf16 --dropout 0.1 --temperature 0.1 --weight-decay 0.05 '
            f'--ckpt-minutes 10 --keep-ckpts 1 --rate {rate} --steps {steps} '
            f'--ckpt-dir "{directory}" --goal-rule {shlex.quote(GOAL_RULE)} $fresh || exit $?; fi; '
            f'cp "{directory}/config.json" out/fit-configs/{name}.json; }}')


def gate_check(name, key, start, minutes):
    # Absolute stage clock, not a fresh allowance when this row starts.
    return (f'gate_start={start}; now=$(date +%s) || exit 1; '
            f'if [ "$((now - gate_start))" -ge {minutes * 60} ]; then '
            f'echo "cancel {name}: gate {key} not opened within {minutes} min"; '
            f'mkdir -p out && touch out/.cancel-{name} || exit 1; exit 0; fi; ')


def gate_prefix(name, key, start, minutes):
    return (f'until [ -f out/.go-{key} ]; do ' + gate_check(name, key, start, minutes)
            + 'sleep 1 || exit 1; done && ')


def task_lines(call, par=1, gated=0, share=False, gate_wait=240, start=None):
    if not 0 <= gate_wait <= 2147483647:
        raise ValueError('invalid gate wait')
    if start is None:
        start = int(time.time())
    if par < 1 or gated < 0:
        raise ValueError("par must be positive and gated nonnegative")
    prefix = ('. /media/docker/work/jepa-play/env/env.sh && export XLA_PYTHON_CLIENT_PREALLOCATE=false && '
              f'{{ [ -f "$RO02_RUN/README" ] || printf \'%s\\n\' {shlex.quote(README)} > "$RO02_RUN/README"; }} && '
              'mkdir -p out/fit-configs && ')
    if par == 1 and gated == 0:
        return [f'{name}\t{gpu}\tckpt/p\t' + prefix + ' && '.join(fit_command(lane, i) for lane, i in queue)
                for name, gpu, queue in QUEUES[call]]
    queues = [[[] for _ in range(par + gated)] for _ in QUEUES[call]]
    for row, (_, _, fits) in enumerate(QUEUES[call]):
        for index, fit in enumerate(fits):
            queues[row][index % (par + gated)].append(fit)
    # Fill otherwise idle gated slots by moving, never duplicating, another card's queued work.
    if share:
        for row in range(len(queues)):
            for slot in range(par, par + gated):
                if queues[row][slot]:
                    continue
                donors = [(len(chain), r, s) for r, chains in enumerate(queues) if r != row
                          for s, chain in enumerate(chains) if len(chain) > 1]
                if donors:
                    _, r, s = max(donors)
                    queues[row][slot].append(queues[r][s].pop())
    lines = []
    for row, (name, gpu, _) in enumerate(QUEUES[call]):
        for slot, queue in enumerate(queues[row]):
            if slot >= par and not queue:
                continue
            suffix = f'-{slot + 1}' if slot < par else f'-g{slot - par + 1}'
            key = f'{gpu}-{slot - par + 1}'
            gate = gate_prefix(name + suffix, key, start, gate_wait) if slot >= par else ''
            command = gate + prefix + (' && '.join(fit_command(lane, i) for lane, i in queue) or ':')
            lines.append(f'{name}{suffix}\t{gpu}\tckpt/p\t{command}')
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("call", choices=("A", "B"))
    parser.add_argument("--par", type=int, default=1)
    parser.add_argument("--gated", type=int, default=0)
    parser.add_argument('--gate-wait', type=int, default=240)
    parser.add_argument('--stage-start', type=int)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    if args.par < 1 or args.gated < 0:
        parser.error("--par must be positive and --gated nonnegative")
    verify_freeze()
    print("\n".join(task_lines(args.call, args.par, args.gated, args.share, args.gate_wait, args.stage_start)))


if __name__ == "__main__":
    main()
