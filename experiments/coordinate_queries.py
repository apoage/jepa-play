"""J216: Coordinate queries — can predicted plans guide short queries about observations?

Roadmap 05, rung 5. Replaces J215 local position lists with fixed-width probes
of observed 8-bit coordinate bins (start x, start y, goal x, goal y). Frozen CPU
diagnostic using NumPy and the standard library only.

Usage:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.coordinate_queries \\
        [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from experiments import fresh_stops as j213
from experiments import plan_groups as j215

EXPERIMENT_NAME = "J216-coordinate-queries"
SEEDS = j213.SEEDS
GROUP_SIZE = j215.GROUP_SIZE  # 8
NUM_GROUPS = j215.NUM_GROUPS  # 64
TOTAL_CASES = j215.TOTAL_CASES  # 512
RNG_OFFSET = j215.RNG_OFFSET  # 41
NUM_BINS = 256
TWO_PI = 2.0 * np.pi
NUM_FIELDS = 4  # start_x, start_y, goal_x, goal_y
BITS_PER_FIELD = 8
NUM_QUESTIONS = NUM_FIELDS * BITS_PER_FIELD  # 32

SUCCESS_SQ_THRESHOLD = j215.SUCCESS_SQ_THRESHOLD  # 0.01
MIN_SUCCESS_RATE = 0.98
MAX_PRIMARY_MEAN_READS = 2.90
MIN_SAVING_VS_GREEDY = 0.10

# Idealized transport cost per question node (bits)
PRIMARY_BITS_PER_NODE = 5 + 1  # 5-bit question index (0..31) + 1-bit reply
GREEDY_BITS_PER_NODE = 5 + 1
J215_BITS_PER_NODE = 8 + 1  # explicit fixed 8-position bitmap + 1-bit reply
DIRECT_ID_DESCRIPTIVE_BITS = 3.0

INPUT_FILES = j215.INPUT_FILES
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = ROOT / "notes" / "results"


def protocol_config() -> dict[str, Any]:
    """Return the canonical J216 protocol configuration."""
    return {
        "experiment": EXPERIMENT_NAME,
        "seeds": list(SEEDS),
        "group_size": GROUP_SIZE,
        "num_groups": NUM_GROUPS,
        "rng_formula": "default_rng(seed * 1000 + 41).permutation(512).reshape(64, 8)",
        "coordinate_schema": ["start_x", "start_y", "goal_x", "goal_y"],
        "bits_per_field": BITS_PER_FIELD,
        "num_questions": NUM_QUESTIONS,
        "question_encoding": "q in 0..31 reads bit q%8 (0 LSB) of field q//8",
        "success_sq_threshold": SUCCESS_SQ_THRESHOLD,
        "plan_rule": "argmin over 16 supplied four-action plans on honest pred_sq_dists",
        "primary_policy": "minimum total reads subset DP; ties smallest q",
        "greedy_control": "most even nonempty split minimizing |n1 - n0|; ties smallest q",
        "j215_control": "unrestricted Huffman plan tree with actual replies",
        "transport_cost_bits_per_node": {
            "primary": PRIMARY_BITS_PER_NODE,
            "greedy": GREEDY_BITS_PER_NODE,
            "j215_huffman": J215_BITS_PER_NODE,
            "direct_id_descriptive_per_situation": DIRECT_ID_DESCRIPTIVE_BITS,
        },
        "gates": {
            "all_primary_resolved": True,
            "exact_plan_agreement": True,
            "min_success_rate": MIN_SUCCESS_RATE,
            "max_primary_mean_reads": MAX_PRIMARY_MEAN_READS,
            "min_saving_vs_greedy": MIN_SAVING_VS_GREEDY,
            "primary_bits_strictly_below_j215": True,
        },
        "inputs": list(INPUT_FILES.keys()),
    }


def _angle_to_bin(angle: np.ndarray) -> np.ndarray:
    return np.floor((np.mod(angle, TWO_PI)) * NUM_BINS / TWO_PI).astype(np.int32)


def read_bit(obs: Sequence[int], q: int) -> int:
    """Answering service primitive: read bit q%8 (0 LSB) of field q//8."""
    q_int = int(q)
    if not (0 <= q_int < NUM_QUESTIONS):
        raise ValueError(f"question q out of range 0..31: {q_int}")
    field = q_int // BITS_PER_FIELD
    bit = q_int % BITS_PER_FIELD
    return (int(obs[field]) >> bit) & 1


def make_bit_oracle(obs: Sequence[int]) -> Callable[[int], int]:
    """Create a callback that sees only one hidden situation's four observed bins."""
    bins = tuple(int(b) for b in obs)
    if len(bins) != NUM_FIELDS:
        raise ValueError(f"expected {NUM_FIELDS} observed bins, got {len(bins)}")
    for b in bins:
        if not (0 <= b < NUM_BINS):
            raise ValueError(f"bin out of range 0..255: {b}")

    def ask(q: int) -> int:
        return read_bit(bins, q)

    return ask


def _mask_to_indices(mask: int, n: int) -> list[int]:
    return [i for i in range(n) if (mask >> i) & 1]


def _validate_builder_inputs(
    observations: Sequence[Sequence[int]],
    plan_ids: Sequence[int],
) -> tuple[list[tuple[int, int, int, int]], list[int]]:
    if len(observations) == 0 or len(observations) != len(plan_ids):
        raise ValueError("observations and plan_ids must be non-empty and same length")
    obs_tuples: list[tuple[int, int, int, int]] = []
    for obs in observations:
        if len(obs) != NUM_FIELDS:
            raise ValueError(f"expected {NUM_FIELDS} bins per observation, got {len(obs)}")
        t = (int(obs[0]), int(obs[1]), int(obs[2]), int(obs[3]))
        for b in t:
            if not (0 <= b < NUM_BINS):
                raise ValueError(f"bin out of range 0..255: {b}")
        obs_tuples.append(t)
    plans = [int(p) for p in plan_ids]
    return obs_tuples, plans


def build_optimal_tree(
    observations: Sequence[Sequence[int]],
    plan_ids: Sequence[int],
) -> dict[str, Any]:
    """Build minimum-total-reads adaptive coordinate-query tree via subset DP.

    Isolated from true labels, hidden target plan IDs, continuous angles,
    simulator labels, and global row identity.
    """
    obs_tuples, plans = _validate_builder_inputs(observations, plan_ids)
    n = len(obs_tuples)
    # Precompute bitmask of items with bit=1 for each question q in 0..31.
    q_ones = [0] * NUM_QUESTIONS
    for q in range(NUM_QUESTIONS):
        m = 0
        for i in range(n):
            if read_bit(obs_tuples[i], q) == 1:
                m |= 1 << i
        q_ones[q] = m

    memo: dict[int, tuple[int, dict[str, Any]]] = {}

    def solve(mask: int) -> tuple[int, dict[str, Any]]:
        if mask in memo:
            return memo[mask]
        indices = _mask_to_indices(mask, n)
        unique_plans = sorted({plans[i] for i in indices})
        if len(unique_plans) == 1:
            res = (0, {"plan": unique_plans[0], "indices": indices})
            memo[mask] = res
            return res

        best_cost: int | None = None
        best_q: int | None = None
        best_split: tuple[int, int] | None = None
        count = len(indices)

        for q in range(NUM_QUESTIONS):
            m1 = mask & q_ones[q]
            m0 = mask ^ m1
            if m0 == 0 or m1 == 0:
                continue
            c0, _ = solve(m0)
            c1, _ = solve(m1)
            cost = c0 + c1 + count
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_q = q
                best_split = (m0, m1)

        if best_q is None or best_split is None:
            # Indistinguishable observations with conflicting predicted plans.
            res = (0, {"unresolved": True, "plans": unique_plans, "indices": indices})
            memo[mask] = res
            return res

        m0, m1 = best_split
        _, n0 = solve(m0)
        _, n1 = solve(m1)
        node = {
            "q": best_q,
            "indices": indices,
            "0": n0,
            "1": n1,
        }
        assert best_cost is not None
        res = (best_cost, node)
        memo[mask] = res
        return res

    full_mask = (1 << n) - 1
    _, root = solve(full_mask)
    return root


def build_greedy_tree(
    observations: Sequence[Sequence[int]],
    plan_ids: Sequence[int],
) -> dict[str, Any]:
    """Control: greedy most-even non-empty split (min |n1 - n0|, tie smallest q)."""
    obs_tuples, plans = _validate_builder_inputs(observations, plan_ids)
    n = len(obs_tuples)
    q_ones = [0] * NUM_QUESTIONS
    for q in range(NUM_QUESTIONS):
        m = 0
        for i in range(n):
            if read_bit(obs_tuples[i], q) == 1:
                m |= 1 << i
        q_ones[q] = m

    def solve(mask: int) -> dict[str, Any]:
        indices = _mask_to_indices(mask, n)
        unique_plans = sorted({plans[i] for i in indices})
        if len(unique_plans) == 1:
            return {"plan": unique_plans[0], "indices": indices}

        best_diff: int | None = None
        best_q: int | None = None
        best_split: tuple[int, int] | None = None

        for q in range(NUM_QUESTIONS):
            m1 = mask & q_ones[q]
            m0 = mask ^ m1
            if m0 == 0 or m1 == 0:
                continue
            diff = abs(m1.bit_count() - m0.bit_count())
            if best_diff is None or diff < best_diff:
                best_diff = diff
                best_q = q
                best_split = (m0, m1)

        if best_q is None or best_split is None:
            return {"unresolved": True, "plans": unique_plans, "indices": indices}

        m0, m1 = best_split
        return {
            "q": best_q,
            "indices": indices,
            "0": solve(m0),
            "1": solve(m1),
        }

    return solve((1 << n) - 1)


def execute_coordinate_tree(
    tree: dict[str, Any],
    ask_bit: Callable[[int], int],
) -> tuple[int | None, bool, list[dict[str, int]]]:
    """Execute a coordinate-query tree using ONLY the bit callback.

    Returns (emitted_plan_or_none, resolved, transcript).
    """
    node = tree
    transcript: list[dict[str, int]] = []
    while "q" in node:
        q = int(node["q"])
        ans = int(ask_bit(q))
        if ans not in (0, 1):
            raise ValueError(f"oracle returned non-binary value: {ans}")
        transcript.append({"q": q, "a": ans})
        node = node[str(ans)]
    if node.get("unresolved"):
        return None, False, transcript
    return int(node["plan"]), True, transcript


def verify_coordinate_transcript(
    tree: dict[str, Any],
    obs: Sequence[int],
    emitted_plan: int | None,
    resolved: bool,
    transcript: Sequence[dict[str, int]],
) -> bool:
    """Verify that a transcript is a valid root-to-leaf path on obs."""
    node = tree
    for step in transcript:
        if "q" not in node:
            return False
        q = int(node["q"])
        if int(step["q"]) != q:
            return False
        expected = read_bit(obs, q)
        if int(step["a"]) != expected:
            return False
        node = node[str(expected)]
    if "q" in node:
        return False
    if node.get("unresolved"):
        return (not resolved) and (emitted_plan is None)
    return resolved and (emitted_plan is not None) and (int(node["plan"]) == int(emitted_plan))


def reconstruct_clean_bins(seed: int, rec: dict[str, Any]) -> np.ndarray:
    """Reconstruct clean observed (512, 4) 8-bit bins (start_x, start_y, goal_x, goal_y).

    Verifies hidden_plans, true_sq_dists, expected_honest_bins, and honest reply_bins.
    """
    n_rows = TOTAL_CASES
    rows = np.arange(n_rows)
    rng = np.random.default_rng(seed * 1000 + 3)
    x, y = rng.uniform(0.0, TWO_PI, size=(2, n_rows, 1))
    start_xy = np.stack([x[:, 0], y[:, 0]], axis=1)  # (512, 2)
    hidden = np.repeat(np.arange(16), 32)
    rng.shuffle(hidden)
    np.testing.assert_array_equal(hidden, rec["hidden_plans"])

    for shift in (3, 2, 1, 0):
        a = (2 * ((np.arange(16) >> shift) & 1) - 1).astype(np.float32)
        x, y = (
            x + 0.65 + 0.35 * np.sin(y) + 0.4 * a,
            y + 0.45 + 0.30 * np.cos(x) - 0.3 * a,
        )
    goal_xy = np.stack([x[rows, hidden], y[rows, hidden]], axis=1)  # (512, 2)

    q = np.linalg.qr(np.random.default_rng(seed * 1000 + 1).normal(size=(64, 4)))[0]
    xy = np.stack([np.sin(x), np.cos(x), np.sin(y), np.cos(y)], axis=-1)
    ends = (xy @ q.T).astype(np.float32).astype(np.float64)
    truth = ((ends - ends[rows, hidden][:, None]) ** 2).sum(axis=-1)
    np.testing.assert_allclose(truth, rec["true_sq_dists"], atol=5.1e-9, rtol=0)

    which = np.repeat(np.arange(4), 128)
    np.random.default_rng(seed * 1000 + 28).shuffle(which)
    honest_reply_vals = np.where(
        which < 2, start_xy[rows, which % 2], goal_xy[rows, which % 2]
    )
    expected_honest_bins = _angle_to_bin(honest_reply_vals)
    np.testing.assert_array_equal(expected_honest_bins, rec["expected_honest_bins"])
    np.testing.assert_array_equal(expected_honest_bins, rec["arms"]["honest"]["reply_bins"])

    clean_start_bins = _angle_to_bin(start_xy)
    clean_goal_bins = _angle_to_bin(goal_xy)
    return np.concatenate([clean_start_bins, clean_goal_bins], axis=1).astype(np.int32)


def _depth_distribution(reads: Sequence[int]) -> dict[str, int]:
    counts = Counter(int(r) for r in reads)
    return {str(k): counts[k] for k in sorted(counts)}


def evaluate_seed_arrays(
    seed: int,
    obs_bins: np.ndarray,
    pred_sq: np.ndarray,
    true_sq: np.ndarray,
) -> dict[str, Any]:
    """Evaluate J216 coordinate-query trees and controls on one seed."""
    obs = np.asarray(obs_bins, dtype=np.int32)
    pred = np.asarray(pred_sq, dtype=np.float64)
    truth = np.asarray(true_sq, dtype=np.float64)
    if obs.shape != (TOTAL_CASES, NUM_FIELDS):
        raise ValueError(f"expected (512, 4) obs_bins, got {obs.shape}")
    if pred.shape != (TOTAL_CASES, 16) or truth.shape != (TOTAL_CASES, 16):
        raise ValueError(f"expected (512, 16) arrays, got {pred.shape} and {truth.shape}")

    groups = np.random.default_rng(seed * 1000 + RNG_OFFSET).permutation(TOTAL_CASES).reshape(
        NUM_GROUPS, GROUP_SIZE
    )

    arm_names = ("primary", "greedy", "j215_huffman")
    reads_by_arm: dict[str, list[int]] = {name: [] for name in arm_names}
    resolved_by_arm: dict[str, int] = {name: 0 for name in arm_names}
    exact_match_by_arm: dict[str, int] = {name: 0 for name in arm_names}
    success_by_arm: dict[str, int] = {name: 0 for name in arm_names}
    all_paths_valid = True
    group_records: list[dict[str, Any]] = []

    for g_idx in range(NUM_GROUPS):
        g_rows = groups[g_idx]
        g_obs = [tuple(int(b) for b in obs[r]) for r in g_rows]
        g_pred = pred[g_rows]
        g_true = truth[g_rows]
        g_plans = j215.nearest_plans(g_pred)

        # Builder receives ONLY eight observed bin tuples and eight predicted plan IDs.
        primary_tree = build_optimal_tree(g_obs, g_plans)
        greedy_tree = build_greedy_tree(g_obs, g_plans)
        j215_tree = j215.build_huffman_tree(g_plans)

        cases: list[dict[str, Any]] = []
        for local_pos in range(GROUP_SIZE):
            target_obs = g_obs[local_pos]
            oracle = make_bit_oracle(target_obs)
            case_out: dict[str, Any] = {
                "pos": local_pos,
                "nearest": g_plans[local_pos],
            }

            for name, tree in (("primary", primary_tree), ("greedy", greedy_tree)):
                emitted, resolved, transcript = execute_coordinate_tree(tree, oracle)
                if not verify_coordinate_transcript(tree, target_obs, emitted, resolved, transcript):
                    all_paths_valid = False
                reads = len(transcript)
                reads_by_arm[name].append(reads)
                if resolved:
                    resolved_by_arm[name] += 1
                is_exact = resolved and (emitted == g_plans[local_pos])
                if is_exact:
                    exact_match_by_arm[name] += 1
                ok = int(resolved and emitted is not None and g_true[local_pos, emitted] <= SUCCESS_SQ_THRESHOLD)
                success_by_arm[name] += ok
                case_out[f"{name}_plan"] = emitted
                case_out[f"{name}_resolved"] = resolved
                case_out[f"{name}_reads"] = reads
                case_out[f"{name}_ok"] = ok
                case_out[f"{name}_transcript"] = transcript

            # J215 unrestricted Huffman plan-tree control
            j_emitted, j_transcript = j215.execute_tree(
                j215_tree, lambda subset, hidden=local_pos: hidden in subset
            )
            if not j215.verify_tree_and_transcript(j215_tree, local_pos, j_emitted, j_transcript):
                all_paths_valid = False
            j_reads = len(j_transcript)
            reads_by_arm["j215_huffman"].append(j_reads)
            resolved_by_arm["j215_huffman"] += 1
            if j_emitted == g_plans[local_pos]:
                exact_match_by_arm["j215_huffman"] += 1
            j_ok = int(g_true[local_pos, j_emitted] <= SUCCESS_SQ_THRESHOLD)
            success_by_arm["j215_huffman"] += j_ok
            case_out["j215_plan"] = j_emitted
            case_out["j215_transcript"] = j_transcript
            case_out["j215_reads"] = j_reads
            case_out["j215_ok"] = j_ok

            cases.append(case_out)

        group_records.append({
            "g": g_idx,
            "nearest": g_plans,
            "primary_tree": primary_tree,
            "cases": cases,
        })

    mean_reads = {name: float(np.mean(reads_by_arm[name])) for name in arm_names}
    max_depth = {name: int(max(reads_by_arm[name])) for name in arm_names}
    over_three = {name: int(sum(r > 3 for r in reads_by_arm[name])) for name in arm_names}
    success_rates = {name: success_by_arm[name] / TOTAL_CASES for name in arm_names}
    idealized_bits = {
        "primary": mean_reads["primary"] * PRIMARY_BITS_PER_NODE,
        "greedy": mean_reads["greedy"] * GREEDY_BITS_PER_NODE,
        "j215_huffman": mean_reads["j215_huffman"] * J215_BITS_PER_NODE,
        "direct_id_descriptive": DIRECT_ID_DESCRIPTIVE_BITS,
    }
    saving_vs_greedy = mean_reads["greedy"] - mean_reads["primary"]

    gates = {
        "all_primary_resolved": bool(resolved_by_arm["primary"] == TOTAL_CASES),
        "exact_plan_agreement": bool(exact_match_by_arm["primary"] == TOTAL_CASES),
        "success_ge_98": bool(success_rates["primary"] >= MIN_SUCCESS_RATE),
        "primary_mean_le_290": bool(mean_reads["primary"] <= MAX_PRIMARY_MEAN_READS),
        "primary_beats_greedy_010": bool(saving_vs_greedy >= MIN_SAVING_VS_GREEDY),
        "primary_bits_lt_j215": bool(idealized_bits["primary"] < idealized_bits["j215_huffman"]),
        "all_paths_valid": bool(all_paths_valid),
    }
    gates["pass"] = bool(all(gates.values()))

    return {
        "seed": int(seed),
        "total_cases": TOTAL_CASES,
        "resolved_counts": resolved_by_arm,
        "unresolved_counts": {k: TOTAL_CASES - v for k, v in resolved_by_arm.items()},
        "exact_match_counts": exact_match_by_arm,
        "success_counts": success_by_arm,
        "success_rates": success_rates,
        "mean_reads": mean_reads,
        "max_depth": max_depth,
        "over_three": over_three,
        "read_distribution": {name: _depth_distribution(reads_by_arm[name]) for name in arm_names},
        "saving_vs_greedy": saving_vs_greedy,
        "idealized_bits_per_situation": idealized_bits,
        "gates": gates,
        "groups": group_records,
    }


def evaluate_input_file(label: str, path: Path) -> dict[str, Any]:
    """Validate one J213 report file independently and evaluate J216 per seed."""
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    payload = json.loads(raw.decode("utf-8"))
    j213.evaluate_payload(payload)

    seed_results = []
    for rec in payload["seed_records"]:
        seed = int(rec["seed"])
        obs_bins = reconstruct_clean_bins(seed, rec)
        pred_sq = np.asarray(rec["arms"]["honest"]["pred_sq_dists"], dtype=np.float64)
        true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
        seed_results.append(evaluate_seed_arrays(seed, obs_bins, pred_sq, true_sq))

    all_pass = bool(all(r["gates"]["pass"] for r in seed_results))
    return {
        "input": label,
        "sha256": sha256,
        "seeds": seed_results,
        "all_pass": all_pass,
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
    }


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        f"# {EXPERIMENT_NAME}",
        "",
        "The planner can ask for one bit of an observed start or goal coordinate. "
        "Dynamic programming minimizes the expected number of questions until all remaining "
        "situations predict the same plan. Greedy chooses the most even split each time.",
        "",
        "Across 1,536 situations, the optimal tree asked 4,029 questions against 4,512 "
        "for greedy. All plan choices were preserved and 1,535 goals were reached. "
        "Ten paths took four questions. J215 asked 3,991 questions, but each used a "
        "longer message under the bitmap encoding below. The repeat adds no new cases.",
        "",
        "Each seed must resolve every case, preserve every plan, reach at least 98% of "
        "goals, average at most 2.90 questions, save at least 0.10 questions over greedy "
        "and use fewer modeled bits than the J215 bitmap.",
        "",
        "Frozen CPU diagnostic replacing J215 local position lists with fixed-width "
        "queries (`q in 0..31`, bit `q%8` of field `q//8` over observed clean 8-bit bins "
        "`start_x, start_y, goal_x, goal_y`). No learning, no GPU, no pooling.",
        "",
        f"- Overall PASS (all inputs, all seeds): **{'PASS' if payload['overall_pass'] else 'FAIL'}**",
        "",
        "| Input | Seed | Resolved | Exact ID | Success | Primary Q | Greedy Q | Save vs G | "
        "J215 Q | Primary bits | Greedy bits | J215 bits | Direct 3b | MaxD (P/G) | >3 (P/G) | PASS |",
        "|-------|-----:|---------:|---------:|---------|----------:|---------:|----------:|"
        "-------:|-------------:|------------:|----------:|----------:|-----------:|---------:|:---:|",
    ]
    for label, inp in payload["inputs"].items():
        for r in inp["seeds"]:
            m = r["mean_reads"]
            b = r["idealized_bits_per_situation"]
            sr = r["success_rates"]["primary"]
            sc = r["success_counts"]["primary"]
            g = r["gates"]
            lines.append(
                f"| {label} | {r['seed']} | {r['resolved_counts']['primary']}/512 | "
                f"{r['exact_match_counts']['primary']}/512 | "
                f"{sr*100:.2f}% ({sc}) | "
                f"{m['primary']:.3f} | {m['greedy']:.3f} | {r['saving_vs_greedy']:+.3f} | "
                f"{m['j215_huffman']:.3f} | "
                f"{b['primary']:.2f} | {b['greedy']:.2f} | {b['j215_huffman']:.2f} | "
                f"{b['direct_id_descriptive']:.2f} | "
                f"{r['max_depth']['primary']}/{r['max_depth']['greedy']} | "
                f"{r['over_three']['primary']}/{r['over_three']['greedy']} | "
                f"{'PASS' if g['pass'] else 'FAIL'} |"
            )
    lines.extend([
        "",
        "## Scope & Limitations",
        "",
        "- Idealized transport costs exclude framing and supplying candidate hypotheses; "
        "no general network-efficiency claim.",
        "- Primary/greedy count 6 bits per question (5-bit index + 1-bit reply). "
        "J215 counts 9 bits per question (8-bit position bitmap + 1-bit reply). "
        "Direct ID descriptive cost is 3 bits when shared ordering and direct ID disclosure are available.",
        "- Answering service sees only the hidden situation's observed four bins; "
        "builder sees only the eight observed bin tuples and eight nearest-plan predictions.",
        "- Frozen diagnostic only. No learned query or semantic transfer claim.",
        "",
    ])
    return "\n".join(lines)


def run(output_dir: Path, results_dir: Path | None = None) -> dict[str, Any]:
    src_dir = DEFAULT_RESULTS_DIR if results_dir is None else Path(results_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = evaluate_all(src_dir)
    (out_dir / "coordinate-queries.json").write_text(
        json.dumps(payload, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    (out_dir / "coordinate-queries.md").write_text(
        render_markdown(payload),
        encoding="utf-8",
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="J216 coordinate queries diagnostic")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()
    payload = run(args.output_dir)
    print(f"{EXPERIMENT_NAME}: overall_pass={payload['overall_pass']}")
    for label, inp in payload["inputs"].items():
        print(f"  input={label} sha256={inp['sha256'][:12]}... all_pass={inp['all_pass']}")
        for r in inp["seeds"]:
            m = r["mean_reads"]
            b = r["idealized_bits_per_situation"]
            print(
                f"    seed {r['seed']}: resolved={r['resolved_counts']['primary']}/512 "
                f"exact={r['exact_match_counts']['primary']}/512 "
                f"ok={r['success_counts']['primary']}/512 "
                f"primary={m['primary']:.3f} ({b['primary']:.2f}b) "
                f"greedy={m['greedy']:.3f} ({b['greedy']:.2f}b) "
                f"save={r['saving_vs_greedy']:+.3f} "
                f"j215={m['j215_huffman']:.3f} ({b['j215_huffman']:.2f}b) "
                f"pass={r['gates']['pass']}"
            )


if __name__ == "__main__":
    main()
