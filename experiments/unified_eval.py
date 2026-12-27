"""Evaluate harmonized demonstrations, paired transfer and old deadline cost."""
import argparse
import json
from pathlib import Path

from experiments import (disconnect_run, disconnect_score, integrated_memory,
                         investigate_fit, legacy_cost, persistence_score,
                         rollout_score, unified_fit)

SEED = 492000
MEMORY = tuple(range(493000, 493016))
ARMS = ("baseline", "unified")


def run(policies, root, *, seed=SEED, n=32, memory_seeds=MEMORY):
    disconnect_run.run(policies, root, seed=seed, n=n)
    integrated_memory.run_eval(
        policies, out_path=root / "memory.jsonl", seeds=memory_seeds,
        delays=(1, 2, 3), orders=(0, 1), goals=(0, 1),
        modes=("offline_complete", "online_complete", "offline_gap", "clean",
               "absent", "conflict", "spoof"),
        variants=("aligned",), expected_policies=tuple(policies),
    )
    legacy_cost.run(policies, root / "legacy.jsonl", seed=seed, n=n)


def score(root, *, seed=SEED, n=32, memory_seeds=MEMORY,
          policies=disconnect_score.EXPECTED_POLICIES):
    results, memory = {}, {}
    scripts = {}
    for arm in ARMS:
        d = root / arm
        kwargs = dict(seed=seed, n=n, policies=policies)
        task = disconnect_score.score_directory(d, **kwargs)
        legacy = legacy_cost.score(d / "legacy.jsonl", **kwargs)
        with (d / "memory.jsonl").open() as source:
            memory[arm] = persistence_score.score_memory_rows(
                map(json.loads, source), expected_policies=policies, seeds=memory_seeds)
        results[arm] = dict(task=task, legacy=legacy, memory=memory[arm]["policies"])
        for condition in ("connected", "offline"):
            with (d / f"{condition}.jsonl").open() as source:
                rows = {(r["variant"], tuple(r["key"])): r for r in map(json.loads, source)
                        if r["policy"] == "script"}
            if not rows or rows != scripts.setdefault(condition, rows):
                raise ValueError(f"Different {condition} script controls")
    retention = rollout_score._check_memory_gates(
        memory["unified"], memory["baseline"], policies=policies)
    paired_memory = persistence_score._paired_counts(
        memory["baseline"]["episodes"], memory["unified"]["episodes"])
    passed = retention["passed"] and results["unified"]["task"]["gates"]["passed"]
    comparisons = {}
    for policy in policies:
        comparisons[policy] = {}
        for delay in ("1", "2"):
            before, after = [results[a]["task"]["combined_summaries"]
                             [policy + "/feedback"]["per_delay"][delay] for a in ARMS]
            gain = (after["full_7_strict_groups"] - before["full_7_strict_groups"]) / after["groups"]
            ok = gain >= 0.20 and after["connected_only_strict_rate"] >= 0.95
            comparisons[policy][delay] = dict(gain=gain, passed=ok)
            passed = passed and ok
    return dict(passed=passed, comparisons=comparisons, retention=retention,
                paired_memory=paired_memory, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    job = sub.add_parser("run")
    job.add_argument("--baseline", type=Path, required=True)
    job.add_argument("--unified", type=Path, required=True)
    sub.add_parser("score").add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        args.root.mkdir(parents=True, exist_ok=False)
        run(investigate_fit.load_all(args.baseline), args.root / "baseline")
        run(unified_fit.load_all(args.unified), args.root / "unified")
    else:
        report = score(args.root)
        with args.out.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
        print("passed", report["passed"])
