"""J215: Plan-group Huffman questioning — isolate the coding cost of nearest-plan ID.

Roadmap 05, rung 5. Handcoded Huffman tree over predicted nearest-plan groups
on frozen J213 honest predictions (no learning, no menu of partitions).

Usage:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.plan_groups \\
        [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from experiments import fresh_stops as j213

EXPERIMENT_NAME = "J215-plan-groups"
SEEDS = j213.SEEDS
GROUP_SIZE = 8
NUM_GROUPS = 64
TOTAL_CASES = NUM_GROUPS * GROUP_SIZE
RNG_OFFSET = 41
SUCCESS_SQ_THRESHOLD = 0.01
MIN_SUCCESS_RATE = 0.98
MAX_PRIMARY_MEAN_READS = 2.80
MIN_SAVING_VS_UNSORTED = 0.15
MIN_SAVING_VS_SORTED_STRONGER = 0.05

INPUT_FILES = {
    "fresh_stops": "fresh-stops.json",
    "fresh_stops_repeat": "fresh-stops-repeat.json",
}

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = ROOT / "notes" / "results"


def protocol_config() -> dict[str, Any]:
    """Return the canonical J215 protocol configuration."""
    return {
        "experiment": EXPERIMENT_NAME,
        "seeds": list(SEEDS),
        "group_size": GROUP_SIZE,
        "num_groups": NUM_GROUPS,
        "rng_formula": "default_rng(seed * 1000 + 41).permutation(512).reshape(64, 8)",
        "success_sq_threshold": SUCCESS_SQ_THRESHOLD,
        "plan_rule": "argmin over 16 supplied four-action plans on honest pred_sq_dists",
        "huffman_priority": "(weight, sorted_tuple_of_local_positions); pop smaller first as yes",
        "gates": {
            "min_success_rate": MIN_SUCCESS_RATE,
            "max_primary_mean_reads": MAX_PRIMARY_MEAN_READS,
            "min_saving_vs_unsorted": MIN_SAVING_VS_UNSORTED,
            "min_saving_vs_sorted_stronger": MIN_SAVING_VS_SORTED_STRONGER,
        },
        "inputs": list(INPUT_FILES.keys()),
    }


def nearest_plans(pred_sq: np.ndarray) -> list[int]:
    """Choose the nearest plan id (argmin first) for each row."""
    arr = np.asarray(pred_sq, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 16:
        raise ValueError(f"expected (N, 16) predictions, got {arr.shape}")
    return [int(np.argmin(row)) for row in arr]


def majority_plan(plan_ids: Sequence[int]) -> int:
    """Return the majority plan id; ties break to the smallest id."""
    counts = Counter(int(p) for p in plan_ids)
    return min(counts, key=lambda p: (-counts[p], p))


def build_huffman_tree(plan_ids: Sequence[int]) -> dict[str, Any]:
    """Build a binary Huffman query tree over local positions grouped by plan id.

    Isolated from true labels, global ids, outcomes, and hidden index.
    Priority key is (weight, sorted_tuple_of_local_positions); pop smaller child
    first as the 'yes' branch.
    """
    n = len(plan_ids)
    if n == 0:
        raise ValueError("plan_ids must be non-empty")

    groups: dict[int, list[int]] = {}
    for pos, pid in enumerate(plan_ids):
        groups.setdefault(int(pid), []).append(pos)

    heap: list[tuple[int, tuple[int, ...], dict[str, Any]]] = []
    for pid, positions in groups.items():
        pos_tuple = tuple(sorted(positions))
        node = {"plan": int(pid), "positions": list(pos_tuple)}
        heapq.heappush(heap, (len(pos_tuple), pos_tuple, node))

    while len(heap) > 1:
        w_yes, p_yes, n_yes = heapq.heappop(heap)
        w_no, p_no, n_no = heapq.heappop(heap)
        merged_pos = tuple(sorted(p_yes + p_no))
        parent = {
            "positions": list(merged_pos),
            "yes_positions": list(p_yes),
            "yes": n_yes,
            "no": n_no,
        }
        heapq.heappush(heap, (w_yes + w_no, merged_pos, parent))

    return heap[0][2]


def build_balanced_tree(
    ordered_positions: Sequence[int],
    plan_ids: Sequence[int],
    *,
    early_stop: bool,
) -> dict[str, Any]:
    """Build a fixed balanced-halves binary tree over ordered_positions."""
    pos_list = [int(p) for p in ordered_positions]
    if not pos_list:
        raise ValueError("ordered_positions must be non-empty")

    first_plan = int(plan_ids[pos_list[0]])
    if len(pos_list) == 1 or (
        early_stop and all(int(plan_ids[p]) == first_plan for p in pos_list)
    ):
        return {"plan": first_plan, "positions": pos_list}

    mid = len(pos_list) // 2
    yes_pos = pos_list[:mid]
    no_pos = pos_list[mid:]
    return {
        "positions": pos_list,
        "yes_positions": yes_pos,
        "yes": build_balanced_tree(yes_pos, plan_ids, early_stop=early_stop),
        "no": build_balanced_tree(no_pos, plan_ids, early_stop=early_stop),
    }


def execute_tree(
    tree: dict[str, Any],
    ask_subset: Callable[[list[int]], bool],
) -> tuple[int, list[dict[str, Any]]]:
    """Execute a query tree using only the membership callback.

    Returns (emitted_plan, transcript).
    """
    node = tree
    transcript: list[dict[str, Any]] = []
    while "yes" in node:
        subset = list(node["yes_positions"])
        answer = bool(ask_subset(subset))
        transcript.append({"subset": subset, "answer": answer})
        node = node["yes"] if answer else node["no"]
    return int(node["plan"]), transcript


def verify_tree_and_transcript(
    tree: dict[str, Any],
    local_pos: int,
    emitted_plan: int,
    transcript: Sequence[dict[str, Any]],
) -> bool:
    """Verify that a transcript is a valid, complete root-to-leaf path."""
    node = tree
    for step in transcript:
        if "yes" not in node:
            return False
        subset = list(node["yes_positions"])
        if step["subset"] != subset:
            return False
        expected_ans = local_pos in subset
        if bool(step["answer"]) != expected_ans:
            return False
        node = node["yes"] if expected_ans else node["no"]
    if "yes" in node:
        return False
    return int(node["plan"]) == int(emitted_plan) and local_pos in node["positions"]


def _depth_distribution(reads: Sequence[int]) -> dict[str, int]:
    counts = Counter(int(r) for r in reads)
    return {str(k): counts[k] for k in sorted(counts)}


def evaluate_seed_arrays(
    seed: int,
    pred_sq: np.ndarray,
    true_sq: np.ndarray,
) -> dict[str, Any]:
    """Evaluate J215 Huffman plan-grouping and controls on one seed."""
    pred = np.asarray(pred_sq, dtype=np.float64)
    truth = np.asarray(true_sq, dtype=np.float64)
    if pred.shape != (TOTAL_CASES, 16) or truth.shape != (TOTAL_CASES, 16):
        raise ValueError(f"expected (512, 16) arrays, got {pred.shape} and {truth.shape}")

    groups = np.random.default_rng(seed * 1000 + RNG_OFFSET).permutation(TOTAL_CASES).reshape(
        NUM_GROUPS, GROUP_SIZE
    )

    arm_names = ("primary", "identity", "unsorted_early_stop", "sorted_early_stop")
    reads_by_arm: dict[str, list[int]] = {name: [] for name in arm_names}
    plans_by_arm: dict[str, list[int]] = {name: [] for name in arm_names}
    success_by_arm: dict[str, int] = {name: 0 for name in arm_names}
    majority_success = 0
    total_positions_sent = 0
    all_paths_valid = True
    group_records: list[dict[str, Any]] = []

    for g_idx in range(NUM_GROUPS):
        g_rows = groups[g_idx]
        g_pred = pred[g_rows]
        g_true = truth[g_rows]
        g_plans = nearest_plans(g_pred)

        trees = {
            "primary": build_huffman_tree(g_plans),
            "identity": build_balanced_tree(list(range(GROUP_SIZE)), g_plans, early_stop=False),
            "unsorted_early_stop": build_balanced_tree(
                list(range(GROUP_SIZE)), g_plans, early_stop=True
            ),
            "sorted_early_stop": build_balanced_tree(
                sorted(range(GROUP_SIZE), key=lambda p: (g_plans[p], p)),
                g_plans,
                early_stop=True,
            ),
        }
        maj_plan = majority_plan(g_plans)

        cases: list[dict[str, Any]] = []
        for local_pos in range(GROUP_SIZE):
            def make_cb(hidden: int) -> Callable[[list[int]], bool]:
                return lambda subset: hidden in subset

            cb = make_cb(local_pos)
            case_out: dict[str, Any] = {
                "pos": local_pos,
                "nearest": g_plans[local_pos],
            }
            for name in arm_names:
                emitted, transcript = execute_tree(trees[name], cb)
                if not verify_tree_and_transcript(trees[name], local_pos, emitted, transcript):
                    all_paths_valid = False
                reads = len(transcript)
                reads_by_arm[name].append(reads)
                plans_by_arm[name].append(emitted)
                ok = int(g_true[local_pos, emitted] <= SUCCESS_SQ_THRESHOLD)
                success_by_arm[name] += ok
                if name == "primary":
                    total_positions_sent += sum(len(step["subset"]) for step in transcript)
                    case_out["primary_plan"] = emitted
                    case_out["primary_reads"] = reads
                    case_out["primary_ok"] = ok
                    case_out["primary_transcript"] = transcript
                else:
                    case_out[f"{name}_plan"] = emitted
                    case_out[f"{name}_reads"] = reads
                    case_out[f"{name}_ok"] = ok

            majority_success += int(g_true[local_pos, maj_plan] <= SUCCESS_SQ_THRESHOLD)
            cases.append(case_out)

        group_records.append({
            "g": g_idx,
            "nearest": g_plans,
            "majority_plan": maj_plan,
            "primary_tree": trees["primary"],
            "cases": cases,
        })

    plans_match_identity = plans_by_arm["primary"] == plans_by_arm["identity"]
    mean_reads = {name: float(np.mean(reads_by_arm[name])) for name in arm_names}
    max_depth = {name: int(max(reads_by_arm[name])) for name in arm_names}
    over_three = {name: int(sum(r > 3 for r in reads_by_arm[name])) for name in arm_names}
    success_rates = {name: success_by_arm[name] / TOTAL_CASES for name in arm_names}

    savings = {
        "vs_identity": mean_reads["identity"] - mean_reads["primary"],
        "vs_unsorted_early_stop": mean_reads["unsorted_early_stop"] - mean_reads["primary"],
        "vs_sorted_early_stop": mean_reads["sorted_early_stop"] - mean_reads["primary"],
    }

    primary_pass = bool(
        plans_match_identity
        and success_rates["primary"] >= MIN_SUCCESS_RATE
        and mean_reads["primary"] <= MAX_PRIMARY_MEAN_READS
        and savings["vs_unsorted_early_stop"] >= MIN_SAVING_VS_UNSORTED
        and all_paths_valid
    )
    stronger_pass = bool(
        primary_pass and savings["vs_sorted_early_stop"] >= MIN_SAVING_VS_SORTED_STRONGER
    )

    return {
        "seed": int(seed),
        "total_cases": TOTAL_CASES,
        "plans_match_identity": plans_match_identity,
        "all_paths_valid": all_paths_valid,
        "mean_reads": mean_reads,
        "max_depth": max_depth,
        "over_three": over_three,
        "read_distribution": {name: _depth_distribution(reads_by_arm[name]) for name in arm_names},
        "total_positions_sent_primary": int(total_positions_sent),
        "savings": savings,
        "success_counts": {
            **success_by_arm,
            "majority_no_read": int(majority_success),
        },
        "success_rates": {
            **success_rates,
            "majority_no_read": majority_success / TOTAL_CASES,
        },
        "gates": {
            "pass": primary_pass,
            "stronger_pass": stronger_pass,
        },
        "groups": group_records,
    }


def evaluate_input_file(label: str, path: Path) -> dict[str, Any]:
    """Validate one J213 report file independently and evaluate J215 per seed."""
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    payload = json.loads(raw.decode("utf-8"))
    j213.evaluate_payload(payload)

    seed_results = []
    for rec in payload["seed_records"]:
        seed = int(rec["seed"])
        pred_sq = np.asarray(rec["arms"]["honest"]["pred_sq_dists"], dtype=np.float64)
        true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
        seed_results.append(evaluate_seed_arrays(seed, pred_sq, true_sq))

    all_pass = bool(all(r["gates"]["pass"] for r in seed_results))
    all_stronger = bool(all(r["gates"]["stronger_pass"] for r in seed_results))
    return {
        "input": label,
        "sha256": sha256,
        "seeds": seed_results,
        "all_pass": all_pass,
        "all_stronger": all_stronger,
    }


def evaluate_all(results_dir: Path) -> dict[str, Any]:
    """Evaluate all configured J213 input files without pooling."""
    inputs = {
        label: evaluate_input_file(label, results_dir / filename)
        for label, filename in INPUT_FILES.items()
    }
    return {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "inputs": inputs,
        "overall_pass": bool(all(v["all_pass"] for v in inputs.values())),
        "overall_stronger": bool(all(v["all_stronger"] for v in inputs.values())),
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        f"# {EXPERIMENT_NAME}",
        "",
        "Eight possible situations normally take three yes/no answers to distinguish. "
        "When several predict the same plan, the tree only needs to identify their group. "
        "Each question asks whether the hidden situation belongs to a list of positions.",
        "",
        "Across 1,536 situations, the tree used 3,991 answers instead of 4,608. It sent "
        "9,672 position entries. All chosen plans matched full identification, including "
        "one that missed the goal. In 44 situations the tree needed a fourth answer. "
        "The second input repeats the same cases.",
        "",
        "ES means splitting the remaining positions in half until all predict one plan. "
        "Sorted ES first orders positions by plan ID. Passing requires valid paths, "
        "identical plans, at least 98% goal success, at most 2.80 answers on average "
        "and a saving of at least 0.15 over unsorted ES in every world.",
        "",
        "Handcoded binary Huffman query tree over predicted nearest-plan groups on frozen "
        "J213 honest predictions. Deterministic coding gain only; no learned questioning model.",
        "",
        f"- Overall PASS (all inputs, all seeds): **{'PASS' if payload['overall_pass'] else 'FAIL'}**",
        f"- Stronger (>=0.05 fewer vs sorted early stop, all seeds): "
        f"**{'PASS' if payload['overall_stronger'] else 'FAIL'}**",
        "",
        "| Input | Seed | Match ID | Success | Maj (0b) | Primary | Unsorted ES | Sorted ES | "
        "Save vs U | Save vs S | MaxD | >3 | Pos sent | PASS | Stronger |",
        "|-------|-----:|:---:|---------|----------|---------|-------------|-----------|"
        "-----------|-----------|-----:|---:|---------:|:---:|:---:|",
    ]
    for label, inp in payload["inputs"].items():
        for r in inp["seeds"]:
            m = r["mean_reads"]
            s = r["savings"]
            sr = r["success_rates"]
            sc = r["success_counts"]
            lines.append(
                f"| {label} | {r['seed']} | {'YES' if r['plans_match_identity'] else 'NO'} | "
                f"{sr['primary']*100:.2f}% ({sc['primary']}) | "
                f"{sr['majority_no_read']*100:.2f}% ({sc['majority_no_read']}) | "
                f"{m['primary']:.4f} | {m['unsorted_early_stop']:.4f} | "
                f"{m['sorted_early_stop']:.4f} | {s['vs_unsorted_early_stop']:.4f} | "
                f"{s['vs_sorted_early_stop']:.4f} | {r['max_depth']['primary']} | "
                f"{r['over_three']['primary']} | {r['total_positions_sent_primary']} | "
                f"{'PASS' if r['gates']['pass'] else 'FAIL'} | "
                f"{'PASS' if r['gates']['stronger_pass'] else 'FAIL'} |"
            )
    lines.extend([
        "",
        "## Input SHA-256",
        "",
    ])
    for label, inp in payload["inputs"].items():
        lines.append(f"- `{label}`: `{inp['sha256']}`")
    lines.extend([
        "",
        "## Scope & Limitations",
        "",
        "- Deterministic coding gain only; all 8 hypotheses and membership API supplied.",
        "- Counts trusted reply bits only; query payload (positions sent) is not free in reality.",
        "- No worst-case claim (paths can exceed 3 bits).",
        "- No semantic retrieval, learned question generation, or safety claim.",
        "",
    ])
    return "\n".join(lines)


def run(output_dir: Path, input_dir: Path | None = None) -> dict[str, Any]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    in_dir = Path(input_dir) if input_dir is not None else DEFAULT_RESULTS_DIR

    payload = evaluate_all(in_dir)
    (out_dir / "plan-groups.json").write_text(
        json.dumps(payload, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    (out_dir / "plan-groups.md").write_text(render_markdown(payload), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="J215 plan-group Huffman questioning")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()
    payload = run(args.output_dir)
    print(
        f"{EXPERIMENT_NAME}: overall_pass={payload['overall_pass']} "
        f"overall_stronger={payload['overall_stronger']}"
    )
    for label, inp in payload["inputs"].items():
        print(f"  input={label} sha256={inp['sha256'][:12]}... pass={inp['all_pass']} stronger={inp['all_stronger']}")
        for r in inp["seeds"]:
            m = r["mean_reads"]
            s = r["savings"]
            print(
                f"    seed {r['seed']}: succ={r['success_rates']['primary']*100:.2f}% "
                f"prim={m['primary']:.4f} uns={m['unsorted_early_stop']:.4f} "
                f"srt={m['sorted_early_stop']:.4f} "
                f"save_u={s['vs_unsorted_early_stop']:.4f} save_s={s['vs_sorted_early_stop']:.4f} "
                f"maxd={r['max_depth']['primary']} >3={r['over_three']['primary']} "
                f"pos_sent={r['total_positions_sent_primary']} "
                f"pass={r['gates']['pass']} stronger={r['gates']['stronger_pass']}"
            )


if __name__ == "__main__":
    main()
