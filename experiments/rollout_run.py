"""Evaluate three frozen arms on matched waits and familiar memory."""
import argparse
from pathlib import Path

from experiments import integrated_memory, investigate_fit, rollout_fit, wait_run


def evaluate(policies, root, *, seed=485000, n=16, memory_seeds=tuple(range(486000, 486016))):
    stream = wait_run.run(policies, root, seed=seed, n=n)
    if not stream["all_ok"] or stream["total_episodes"] != 16 * len(policies):
        raise ValueError(f"Visual replay failed for {root}")
    count = integrated_memory.run_eval(
        policies, out_path=root / "memory.jsonl", seeds=memory_seeds,
        delays=(1, 2, 3), orders=(0, 1), goals=(0, 1),
        modes=("offline_complete", "online_complete", "offline_gap", "clean",
               "absent", "conflict", "spoof"),
        variants=("aligned",), expected_policies=tuple(policies),
    )
    if count != len(memory_seeds) * 84 * len(policies):
        raise ValueError(f"Incomplete memory archive for {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    arms = {"baseline": investigate_fit.load_all(args.baseline)}
    for arm in ("double", "rollout"):
        arms[arm] = rollout_fit.load_all(args.trained / arm, arm)
    for arm, policies in arms.items():
        evaluate(policies, args.out / arm)
