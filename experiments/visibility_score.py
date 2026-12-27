"""Recompute both J621 decisions from the delayed and memory action logs."""
import argparse
import json
from pathlib import Path

from experiments import predictor_memory_score, read_live, visibility_eval


def score(root: Path) -> dict:
    delayed = read_live.score_live(root, seeds=visibility_eval.DELAYED_SEEDS)
    with (root / "scores.json").open() as source:
        recorded = json.load(source)
    # The RO02 output directory has a different name after retrieval.
    recorded["contrast"]["root"] = str(root)
    if json.loads(json.dumps(delayed)) != recorded:
        raise ValueError("Delayed replay disagrees with saved scores")

    normal, zero = (
        predictor_memory_score._load_jsonl(root / "memory" / f"{arm}.jsonl")
        for arm in ("normal", "zero")
    )
    memory = predictor_memory_score.score_predictor_memory(
        normal, zero, seeds=visibility_eval.MEMORY_SEEDS
    )
    equal = same_actions(normal, zero)
    return {
        "delayed_passed": delayed["passed"],
        "memory_passed": memory["overall_pass"],
        "identical_memory_actions": equal,
        "passed": delayed["passed"] and memory["overall_pass"] and equal,
        "memory": memory,
    }


def same_actions(normal: list[dict], zero: list[dict]) -> bool:
    """Compare by world and policy after the replay scorer validates the full grid."""
    def traces(rows):
        keys = ("policy", "seed", "delay", "order", "goal", "mode")
        return {tuple(row[k] for k in keys): row["actions"] for row in rows}

    return traces(normal) == traces(zero)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    print(json.dumps(score(parser.parse_args().root), indent=2, allow_nan=False))
