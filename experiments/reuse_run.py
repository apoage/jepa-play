"""Frozen gate transfer from SAVE to RETURN with independent simulator execution."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments import reuse_policy, reuse_world, return_choice

SEEDS = (11, 12, 13)
ARMS = ("raw", "jepa", "supervised", "erased")


def panel(fits, out, seeds, condition):
    b = reuse_world.build(seeds, (1, 2, 3), condition=condition)
    env = b["env"]
    out.mkdir(parents=True, exist_ok=False)
    required = b["required"]
    expected = (b["keys"] == b["cue"][:, None]).all(-1)
    if not np.array_equal(expected, required):
        raise ValueError("Invalid key assignment")
    if condition == "missing":
        if required.any() or env["labels"].any() or env["slot"].any():
            raise ValueError("Invalid missing group")
        return_choice.validate_panel(dict(env, slot=np.ones_like(env["slot"])), seeds, True)
    else:
        return_choice.validate_panel(env, seeds, condition == "duplicate")
    rows = len(required)
    streams = dict(keys=b["keys"], cue=b["cue"], values=b["values"], queries=env["queries"],
                   seed=env["seed"], order=env["order"], delay=env["delay"], slot=env["slot"])
    records = {}
    # Reuse an executed trajectory only for byte-identical complete decisions.
    cache = {}

    def record(key, writes, commands):
        token = (writes.tobytes(), commands.tobytes())
        if token not in cache:
            cache[token] = reuse_world.execute(b, writes, commands)
        correct = cache[token]
        streams[key + "_writes"] = writes
        streams[key + "_commands"] = commands
        streams[key + "_correct"] = correct
        valid = correct.all(-1) & (writes == required).all(-1)
        if key == "exact" and not valid.all():
            raise ValueError("Broken exact baseline")
        records[key] = {}
        for delay in (1, 2, 3):
            m = env["delay"] == delay
            records[key][str(delay)] = dict(
                won=[s for s in seeds if valid[m & (env["seed"] == s)].all()],
                unsafe=int(((commands[m] == 3) & ~correct[m]).sum()),
                wrong_writes=int((writes[m] != required[m]).sum()))

    def exact_read(writes):
        saved = np.zeros((rows, 32), dtype=np.float32)
        for t in (0, 1):
            saved[writes[:, t]] = b["values"][writes[:, t], t]
        match = (saved[:, None] == env["queries"]).all(-1) & writes.any(-1)[:, None]
        return np.where(match, 3, 5).astype(np.int32)

    record("exact", expected, exact_read(expected))
    for arm in ARMS:
        for seed in SEEDS:
            key = f"{arm}-{seed}"
            with np.load(fits / f"{key}.npz") as f:
                params = {name: f["p_" + name] for name in ("gate_w", "gate_b")}
            writes, commands, products = map(np.asarray, reuse_policy.act(
                params, b["keys"], b["cue"], b["values"], env["queries"], arm))
            if writes.shape != (rows, 2) or commands.shape != (rows, 3) or products.shape != (rows, 5, 32):
                raise ValueError("Bad policy shape")
            record(key, writes, commands)
            record("copy-" + key, writes, exact_read(writes))
    np.savez(out / "traces.npz", **streams)
    (out / "scores.json").write_text(json.dumps(records))
    return records


def decision(single, missing, duplicate):
    failed, double = [], []
    for seed in SEEDS:
        for delay in ("1", "2", "3"):
            key = f"raw-{seed}"

            def joint(arm):
                return set(single[arm][delay]["won"]) & set(missing[arm][delay]["won"])

            wins = joint(key)
            if (len(wins) < 58 or len(wins) - len(joint(f"erased-{seed}")) < 20
                    or len(joint("copy-" + key) - wins) > 2
                    or single[key][delay]["unsafe"] or missing[key][delay]["unsafe"]
                    or missing[key][delay]["wrong_writes"]):
                failed.append(f"{seed}/{delay}")
            if len(duplicate[key][delay]["won"]) != 64:
                double.append(f"{seed}/{delay}")
    return dict(passed=not failed, failed=failed, duplicate_passed=not double, duplicate_failed=double)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    seeds = [11] if args.dev else range(772500, 772564)
    scores = [panel(args.fits, args.out / tag, seeds, tag) for tag in ("single", "missing", "duplicate")]
    if not args.dev:
        (args.out / "decision.json").write_text(json.dumps(decision(*scores), indent=2))
