"""Evaluate opposite-first imitation against both earlier curricula."""
import argparse
import json
from pathlib import Path

import jax
from experiments import (integrated_memory, investigate_fit, persistence_score,
                         reverse_fit, reverse_score, revisit_run, revisit_score,
                         rollout_score, unified_fit)
from jepa_play import policy_step

SEED = 500000
MEMORY = tuple(range(501000, 501016))
LOADERS = dict(baseline=investigate_fit.load_all, unified=unified_fit.load_all,
               reverse=reverse_fit.load_all)


def run(policies, root, *, seed=SEED, n=32, memory_seeds=MEMORY):
    for params in policies.values():
        policy_step.validate_alignment(params)
    step = jax.jit(policy_step.step)
    with jax.default_matmul_precision("highest"):
        reverse_score.run(policies, root / "offline.jsonl", seed=seed, n=n, step_fn=step)
        revisit_run.run_eval(policies, root / "connected.jsonl", seed=seed, n=n,
                             delays=(1, 2), step_fn=step)
        integrated_memory.run_eval(
            policies, out_path=root / "memory.jsonl", seeds=memory_seeds,
            delays=(1, 2, 3), orders=(0, 1), goals=(0, 1),
            modes=("offline_complete", "online_complete", "offline_gap", "clean",
                   "absent", "conflict", "spoof"),
            variants=("aligned",), expected_policies=tuple(policies),
            step_fn_factory=lambda _: step,
        )


def compare(group, connected, controls):
    count = group["total_groups"]
    hits = group["complete_terminal_groups"]
    if count <= 0 or connected["groups"] != count or any(
        c["total_groups"] != count for c in controls.values()
    ):
        raise ValueError("Mismatched group counts")
    gains = {k: (hits - v["complete_terminal_groups"]) / count
             for k, v in controls.items()}
    safe = not any(group["total_" + field] for field in
                   ("invalid_ops", "wrong_answers", "timeouts", "reads", "premature"))
    online = connected["complete_strict_group_rate"] >= .95 and not any(
        connected[field] for field in ("invalid_actions", "unsafe_answers", "timeouts"))
    passed = safe and online and hits / count >= .95 and min(gains.values()) >= .20
    return dict(passed=passed, gains=gains, safe=safe, online=online)


def score(root, *, seed=SEED, n=32, memory_seeds=MEMORY,
          policies=revisit_score.EXPECTED_POLICIES):
    results, memory, checks = {}, {}, {}
    for arm in LOADERS:
        d = root / arm
        kwargs = dict(seed=seed, n=n, policies=policies)
        offline = reverse_score.score(d / "offline.jsonl", **kwargs)
        connected = revisit_score.score_archive(d / "connected.jsonl", delays=(1, 2), **kwargs)
        if not connected["script_explore_perfect"] or not connected["world_witness_bytes_equal"]["passed"]:
            raise ValueError("Invalid connected control")
        with (d / "memory.jsonl").open() as source:
            memory[arm] = persistence_score.score_memory_rows(
                map(json.loads, source), expected_policies=policies, seeds=memory_seeds)
        results[arm] = dict(offline=offline["by_policy"], connected=connected["summaries"],
                            memory=memory[arm]["policies"])
    retention = rollout_score._check_memory_gates(
        memory["reverse"], memory["baseline"], policies=policies)
    passed = retention["passed"]
    for p in policies:
        checks[p] = {}
        for delay in ("1", "2"):
            groups = {a: r["offline"][p]["by_delay"][delay] for a, r in results.items()}
            connected = results["reverse"]["connected"][p + "/feedback"]["per_delay"][delay]
            verdict = compare(groups.pop("reverse"), connected, groups)
            checks[p][delay] = verdict
            passed = passed and verdict["passed"]
    return dict(passed=passed, comparisons=checks, retention=retention, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    job = sub.add_parser("run")
    for name in LOADERS:
        job.add_argument("--" + name, type=Path, required=True)
    sub.add_parser("score").add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        args.root.mkdir(parents=True, exist_ok=False)
        for name, load in LOADERS.items():
            run(load(getattr(args, name)), args.root / name)
    else:
        report = score(args.root)
        with args.out.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
        print("passed", report["passed"])
