"""J191: Do coarse state descriptions preserve enough information for planning?

Fixed bin-center symbolic reference diagnostic on fresh seeds using the J190 generator
(205, 206, 207) before fitting a text interface. This is neither a
mathematical upper bound nor language learning.

Usage:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python \\
        -m experiments.word_resolution [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments import action_plans as j183
from experiments import latent_time as j171

EXPERIMENT_NAME = "J191-word-resolution"
SEEDS = (205, 206, 207)
PRIMARY_BINS = 256
DIAGNOSTIC_BINS = (32, 64, 128)
ALL_BINS = (32, 64, 128, 256)

STATE_DIM = j171.STATE_DIM  # 64
HORIZON = j183.HORIZON  # 4
NUM_PLANS = j183.NUM_PLANS  # 16
ACTION_X = j183.ACTION_X  # 0.4
ACTION_Y = j183.ACTION_Y  # -0.3
ENDPOINT_TOL = j183.ENDPOINT_TOL  # 0.10
TWO_PI = 2.0 * np.pi

TEST_TOTAL = j183.TEST_TOTAL  # 512
TEST_PER_PLAN = j183.TEST_PER_PLAN  # 32

MIN_PRIMARY_SUCCESS = 0.95
MIN_ROLLED_MARGIN = 0.30

METHODS = (
    "bins_32",
    "bins_64",
    "bins_128",
    "bins_256",
    "rolled_256",
    "oracle",
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


# --- Lexicon and encoding/decoding ---


def angle_to_bin(angle: float | np.ndarray, n_bins: int) -> int | np.ndarray:
    """Map angle (mod 2*pi) to floor bin index in [0, n_bins - 1]."""
    if type(n_bins) is not int or n_bins <= 0:
        raise ValueError(f"invalid n_bins: {n_bins}")
    wrapped = np.mod(angle, TWO_PI)
    idx = np.floor(wrapped * (n_bins / TWO_PI)).astype(np.int64)
    idx = np.clip(idx, 0, n_bins - 1)
    if np.ndim(angle) == 0:
        return int(idx)
    return idx


def bin_to_center(bin_idx: int | np.ndarray, n_bins: int) -> float | np.ndarray:
    """Return the center angle in [0, 2*pi) for a given bin index."""
    if type(n_bins) is not int or n_bins <= 0:
        raise ValueError(f"invalid n_bins: {n_bins}")
    width = TWO_PI / n_bins
    center = (np.asarray(bin_idx, dtype=np.float64) + 0.5) * width
    if np.ndim(bin_idx) == 0:
        return float(center)
    return center


def make_lexicon(n_bins: int) -> dict[str, tuple[str, float]]:
    """Create a fixed bijection from axis-specific words to (axis, center_angle)."""
    if type(n_bins) is not int or n_bins <= 0:
        raise ValueError(f"invalid n_bins: {n_bins}")
    lex: dict[str, tuple[str, float]] = {}
    for i in range(n_bins):
        center = float(bin_to_center(i, n_bins))
        lex[f"x_{i:03d}"] = ("x", center)
        lex[f"y_{i:03d}"] = ("y", center)
    return lex


def describe_state(x: float, y: float, n_bins: int, reverse: bool = False) -> str:
    """Encode (x, y) independently into two axis-specific words."""
    bx = int(angle_to_bin(float(x), n_bins))
    by = int(angle_to_bin(float(y), n_bins))
    wx = f"x_{bx:03d}"
    wy = f"y_{by:03d}"
    return f"{wy} {wx}" if reverse else f"{wx} {wy}"


def decode_state(desc: str, lexicon: dict[str, tuple[str, float]]) -> tuple[float, float]:
    """Decode a two-word axis-specific state description to (x_center, y_center)."""
    parts = desc.split()
    if len(parts) != 2:
        raise ValueError(f"expected 2 words, got {len(parts)}: {desc!r}")
    coords: dict[str, float] = {}
    for word in parts:
        if word not in lexicon:
            raise ValueError(f"unknown word in description: {word!r}")
        axis, center = lexicon[word]
        if axis in coords:
            raise ValueError(f"duplicate axis {axis!r} in description: {desc!r}")
        coords[axis] = float(center)
    if "x" not in coords or "y" not in coords:
        raise ValueError(f"description missing x or y axis: {desc!r}")
    return coords["x"], coords["y"]


def _sin_cos_4d(x: float | np.ndarray, y: float | np.ndarray) -> np.ndarray:
    return np.stack([np.sin(x), np.cos(x), np.sin(y), np.cos(y)], axis=-1).astype(np.float64)


# --- Isolated symbolic picker ---


def pick_plan_from_words(
    start_desc: str,
    goal_desc: str,
    lexicon: dict[str, tuple[str, float]],
    dynamics_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    action_strings: np.ndarray,
    tie_order: np.ndarray,
) -> tuple[int, bool]:
    """Pick the nearest action plan from ONLY word strings, lexicon, dynamics, actions, and tie order.

    Decodes start and goal words to bin centers, rolls out all 16 action strings
    via the supplied dynamics in float64, and selects the nearest endpoint in
    4D sin/cos L2 squared distance using tie_order.
    """
    sx, sy = decode_state(start_desc, lexicon)
    gx, gy = decode_state(goal_desc, lexicon)
    goal_4d = _sin_cos_4d(gx, gy)

    n_plans = len(action_strings)
    cx = np.full(n_plans, sx, dtype=np.float64)
    cy = np.full(n_plans, sy, dtype=np.float64)
    acts = np.asarray(action_strings, dtype=np.float64)
    for t in range(acts.shape[1]):
        cx, cy = dynamics_fn(cx, cy, acts[:, t])
    end_4d = _sin_cos_4d(cx, cy)
    sq_dists = np.sum((end_4d - goal_4d[None, :]) ** 2, axis=-1)
    if not np.all(np.isfinite(sq_dists)):
        raise ValueError("nonfinite squared distances in symbolic picker")

    order = np.asarray(tie_order, dtype=np.int32)
    ordered = sq_dists[order]
    best = float(np.min(ordered))
    is_tie = int(np.sum(ordered == best)) > 1
    chosen = int(order[int(np.argmin(ordered))])
    return chosen, is_tie


def _step_angles_f64(
    x: np.ndarray, y: np.ndarray, a: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """J183 dynamics in float64."""
    nx, ny = j183.step_angles_action(x.astype(np.float64), y.astype(np.float64), a.astype(np.float64))
    return nx.astype(np.float64), ny.astype(np.float64)


# --- Diagnostics for distinct pairs and conflicts ---


def _input_pair_diagnostics(
    start_descs: list[str],
    goal_descs: list[str],
    hidden_plans: np.ndarray,
) -> dict[str, int]:
    pair_to_plans: dict[tuple[str, str], set[int]] = {}
    for s, g, hp in zip(start_descs, goal_descs, hidden_plans, strict=True):
        key = (s, g)
        pair_to_plans.setdefault(key, set()).add(int(hp))
    distinct_pairs = len(pair_to_plans)
    conflicting_pairs = sum(1 for plans in pair_to_plans.values() if len(plans) > 1)
    return {
        "distinct_input_pairs": distinct_pairs,
        "conflicting_duplicate_pairs": conflicting_pairs,
    }


def _round_matrix(mat: np.ndarray) -> list[list[float]]:
    return [[round(float(val), 8) for val in row] for row in mat]


# --- Per-seed experiment ---


def run_seed(seed: int) -> dict[str, Any]:
    """Run the J191 fixed bin-center word-resolution diagnostic for one seed."""
    # Exact J190 RNG offsets
    q_rng = np.random.default_rng(seed * 1000 + 1)
    test_rng = np.random.default_rng(seed * 1000 + 3)
    tie_rng = np.random.default_rng(seed * 1000 + 8)

    q = j171.make_projection(q_rng, STATE_DIM)

    te_x0 = test_rng.uniform(0.0, TWO_PI, size=TEST_TOTAL)
    te_y0 = test_rng.uniform(0.0, TWO_PI, size=TEST_TOTAL)
    hidden_plans = np.repeat(np.arange(NUM_PLANS, dtype=np.int32), TEST_PER_PLAN)
    test_rng.shuffle(hidden_plans)

    te_xs_all, te_ys_all = j183.rollout_all_plans_angles(te_x0, te_y0)
    te_gx = te_xs_all[np.arange(TEST_TOTAL), hidden_plans, HORIZON]
    te_gy = te_ys_all[np.arange(TEST_TOTAL), hidden_plans, HORIZON]

    te_z_end = j171.project_angles(
        te_xs_all[:, :, HORIZON], te_ys_all[:, :, HORIZON], q
    ).astype(np.float64)
    goals = te_z_end[np.arange(TEST_TOTAL), hidden_plans, :]
    true_sq_dists = np.sum((te_z_end - goals[:, None, :]) ** 2, axis=-1)
    if not np.all(np.isfinite(true_sq_dists)):
        raise ValueError(f"seed {seed}: nonfinite true squared distances")

    candidate_order = np.stack(
        [tie_rng.permutation(NUM_PLANS) for _ in range(TEST_TOTAL)], axis=0
    ).astype(np.int32)

    actions_f64 = j183.ALL_PLANS.astype(np.float64)

    selected: dict[str, list[int]] = {}
    ties: dict[str, int] = {}
    reverse_agreements: dict[str, int] = {}
    pair_stats: dict[str, dict[str, int]] = {}

    for n_bins in ALL_BINS:
        name = f"bins_{n_bins}"
        lex = make_lexicon(n_bins)
        s_fwd = [describe_state(te_x0[i], te_y0[i], n_bins, reverse=False) for i in range(TEST_TOTAL)]
        g_fwd = [describe_state(te_gx[i], te_gy[i], n_bins, reverse=False) for i in range(TEST_TOTAL)]
        s_rev = [describe_state(te_x0[i], te_y0[i], n_bins, reverse=True) for i in range(TEST_TOTAL)]
        g_rev = [describe_state(te_gx[i], te_gy[i], n_bins, reverse=True) for i in range(TEST_TOTAL)]

        ch_fwd: list[int] = []
        ch_rev: list[int] = []
        t_cnt = 0
        for i in range(TEST_TOTAL):
            cf, tf = pick_plan_from_words(
                s_fwd[i], g_fwd[i], lex, _step_angles_f64, actions_f64, candidate_order[i]
            )
            cr, _ = pick_plan_from_words(
                s_rev[i], g_rev[i], lex, _step_angles_f64, actions_f64, candidate_order[i]
            )
            ch_fwd.append(cf)
            ch_rev.append(cr)
            if tf:
                t_cnt += 1

        selected[name] = ch_fwd
        ties[name] = t_cnt
        reverse_agreements[name] = sum(1 for a, b in zip(ch_fwd, ch_rev) if a == b)
        pair_stats[name] = _input_pair_diagnostics(s_fwd, g_fwd, hidden_plans)

        if n_bins == PRIMARY_BINS:
            # Rolled control: roll whole goal descriptions by one across rows
            g_rolled = [g_fwd[(i - 1) % TEST_TOTAL] for i in range(TEST_TOTAL)]
            ch_roll: list[int] = []
            t_roll = 0
            for i in range(TEST_TOTAL):
                cr, tr = pick_plan_from_words(
                    s_fwd[i], g_rolled[i], lex, _step_angles_f64, actions_f64, candidate_order[i]
                )
                ch_roll.append(cr)
                if tr:
                    t_roll += 1
            selected["rolled_256"] = ch_roll
            ties["rolled_256"] = t_roll
            pair_stats["rolled_256"] = _input_pair_diagnostics(s_fwd, g_rolled, hidden_plans)

    # Exact continuous oracle
    oracle_ch, oracle_t = j183.select_plan_with_order(true_sq_dists, candidate_order)
    selected["oracle"] = [int(c) for c in oracle_ch]
    ties["oracle"] = int(np.sum(oracle_t))

    return {
        "seed": seed,
        "hidden_plans": [int(p) for p in hidden_plans],
        "candidate_order": candidate_order.tolist(),
        "true_sq_dists": _round_matrix(true_sq_dists),
        "selected": selected,
        "ties": ties,
        "reverse_agreements": reverse_agreements,
        "pair_stats": pair_stats,
    }


# --- Validation, replay, and gating ---


def _validate_seed_record(rec: dict[str, Any]) -> None:
    seed = rec.get("seed")
    hp = rec.get("hidden_plans", [])
    if len(hp) != TEST_TOTAL or not all(type(p) is int and 0 <= p < NUM_PLANS for p in hp):
        raise ValueError(f"seed {seed}: invalid hidden_plans")
    for p in range(NUM_PLANS):
        if sum(1 for v in hp if v == p) != TEST_PER_PLAN:
            raise ValueError(f"seed {seed}: unbalanced hidden plan {p}")

    co = np.asarray(rec.get("candidate_order", []))
    if (
        co.dtype.kind not in "iu"
        or co.shape != (TEST_TOTAL, NUM_PLANS)
        or np.any(co < 0)
        or np.any(co >= NUM_PLANS)
    ):
        raise ValueError(f"seed {seed}: bad candidate_order")
    expected_perm = np.arange(NUM_PLANS, dtype=np.int32)
    for i in range(TEST_TOTAL):
        if not np.array_equal(np.sort(co[i]), expected_perm):
            raise ValueError(f"seed {seed}: candidate_order[{i}] is not a permutation")

    td = np.asarray(rec.get("true_sq_dists", []), dtype=np.float64)
    if td.shape != (TEST_TOTAL, NUM_PLANS) or not np.all(np.isfinite(td)) or np.any(td < 0):
        raise ValueError(f"seed {seed}: bad true_sq_dists")
    if np.any(td[np.arange(TEST_TOTAL), hp] != 0):
        raise ValueError(f"seed {seed}: hidden plan must reach its exact goal")

    sel = rec.get("selected", {})
    if set(sel.keys()) != set(METHODS):
        raise ValueError(f"seed {seed}: incomplete selected methods")
    for m in METHODS:
        vals = sel.get(m, [])
        if len(vals) != TEST_TOTAL or not all(type(v) is int and 0 <= v < NUM_PLANS for v in vals):
            raise ValueError(f"seed {seed}: invalid selected[{m}]")

    ties = rec.get("ties", {})
    if set(ties.keys()) != set(METHODS):
        raise ValueError(f"seed {seed}: incomplete ties")
    for m in METHODS:
        t = ties.get(m)
        if type(t) is not int or t < 0 or t > TEST_TOTAL:
            raise ValueError(f"seed {seed}: invalid ties[{m}]")

    rev = rec.get("reverse_agreements", {})
    expected_rev = {f"bins_{b}" for b in ALL_BINS}
    if set(rev.keys()) != expected_rev:
        raise ValueError(f"seed {seed}: incomplete reverse_agreements")
    for k in expected_rev:
        v = rev.get(k)
        if type(v) is not int or v < 0 or v > TEST_TOTAL:
            raise ValueError(f"seed {seed}: invalid reverse_agreements[{k}]")

    ps = rec.get("pair_stats", {})
    expected_ps = expected_rev | {"rolled_256"}
    if set(ps.keys()) != expected_ps:
        raise ValueError(f"seed {seed}: incomplete pair_stats")
    for k in expected_ps:
        entry = ps.get(k, {})
        dp = entry.get("distinct_input_pairs")
        cp = entry.get("conflicting_duplicate_pairs")
        if type(dp) is not int or dp < 1 or dp > TEST_TOTAL:
            raise ValueError(f"seed {seed}: invalid distinct_input_pairs for {k}")
        if type(cp) is not int or cp < 0 or cp > min(dp, TEST_TOTAL - dp):
            raise ValueError(f"seed {seed}: invalid conflicting_duplicate_pairs for {k}")


def summarize_seed_replay(seed_rec: dict[str, Any]) -> dict[str, Any]:
    """Compute metrics and per-seed gates from a replay JSON record."""
    _validate_seed_record(seed_rec)
    hidden = np.asarray(seed_rec["hidden_plans"], dtype=np.int32)
    true_sq = np.asarray(seed_rec["true_sq_dists"], dtype=np.float64)
    tol_sq = ENDPOINT_TOL ** 2
    idx = np.arange(TEST_TOTAL)

    method_stats: dict[str, Any] = {}
    for m in METHODS:
        ch = np.asarray(seed_rec["selected"][m], dtype=np.int32)
        chosen_sq = true_sq[idx, ch]
        ok = chosen_sq <= tol_sq
        succ = int(np.sum(ok))
        h1 = int(np.sum(ch == hidden))
        method_stats[m] = {
            "success_count": succ,
            "miss_count": TEST_TOTAL - succ,
            "total": TEST_TOTAL,
            "success_rate": float(succ / TEST_TOTAL),
            "hidden_top1_count": h1,
            "hidden_top1_rate": float(h1 / TEST_TOTAL),
            "ties": int(seed_rec["ties"][m]),
        }

    primary_rate = method_stats["bins_256"]["success_rate"]
    rolled_rate = method_stats["rolled_256"]["success_rate"]
    rev_all_identical = all(
        seed_rec["reverse_agreements"][f"bins_{b}"] == TEST_TOTAL for b in ALL_BINS
    )

    gates = {
        "balanced_split": True,
        "oracle_perfect": bool(method_stats["oracle"]["success_count"] == TEST_TOTAL),
        "reverse_identical_all_res": bool(rev_all_identical),
        "primary_ge_95": bool(primary_rate >= MIN_PRIMARY_SUCCESS),
        "primary_beats_rolled_30pp": bool((primary_rate - rolled_rate) >= MIN_ROLLED_MARGIN),
    }
    gates["passed"] = all(gates.values())

    return {
        "seed": seed_rec["seed"],
        "methods": method_stats,
        "reverse_agreements": seed_rec["reverse_agreements"],
        "pair_stats": seed_rec["pair_stats"],
        "gates": gates,
    }


def protocol_config() -> dict[str, Any]:
    return {
        "seeds": list(SEEDS),
        "primary_bins": PRIMARY_BINS,
        "diagnostic_bins": list(DIAGNOSTIC_BINS),
        "all_bins": list(ALL_BINS),
        "state_dim": STATE_DIM,
        "horizon": HORIZON,
        "num_plans": NUM_PLANS,
        "action_x": ACTION_X,
        "action_y": ACTION_Y,
        "endpoint_tol": ENDPOINT_TOL,
        "test_total": TEST_TOTAL,
        "test_per_plan": TEST_PER_PLAN,
        "min_primary_success": MIN_PRIMARY_SUCCESS,
        "min_rolled_margin": MIN_ROLLED_MARGIN,
    }


def summarize_and_gate(payload: dict[str, Any]) -> dict[str, Any]:
    """Pool across seeds and evaluate overall J191 pass gate."""
    if payload.get("experiment") != EXPERIMENT_NAME or payload.get("config") != protocol_config():
        raise ValueError("wrong or missing protocol")
    rows = payload.get("seeds", [])
    if tuple(r.get("seed") for r in rows) != tuple(SEEDS):
        raise ValueError("wrong seed coverage")

    per_seed = [summarize_seed_replay(r) for r in rows]
    # This deterministic CPU reference is cheap enough to replay in full.
    # A self-consistent summary alone cannot authenticate choices or tie counts.
    for seed, row in zip(SEEDS, rows, strict=True):
        expected = run_seed(seed)
        if json.dumps(row, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError(f"seed {seed}: inconsistent deterministic replay")
    pooled: dict[str, Any] = {}
    for m in METHODS:
        sc = sum(s["methods"][m]["success_count"] for s in per_seed)
        tot = sum(s["methods"][m]["total"] for s in per_seed)
        h1 = sum(s["methods"][m]["hidden_top1_count"] for s in per_seed)
        pooled[m] = {
            "success_count": sc,
            "miss_count": tot - sc,
            "total": tot,
            "success_rate": float(sc / tot),
            "hidden_top1_count": h1,
            "hidden_top1_rate": float(h1 / tot),
            "ties": sum(s["methods"][m]["ties"] for s in per_seed),
        }

    all_seeds_passed = all(s["gates"]["passed"] for s in per_seed)
    summary = {
        "per_seed": per_seed,
        "pooled": pooled,
        "gates": {"all_seeds_passed": all_seeds_passed},
        "overall_pass": bool(all_seeds_passed),
    }
    if "summary" in payload and payload["summary"] != summary:
        raise ValueError("inconsistent saved summary")
    return summary


def render_markdown(payload: dict[str, Any], summary: dict[str, Any]) -> str:
    cfg = payload["config"]
    lines = [
        "# J191: Word Resolution Symbolic Reference Diagnostic",
        "",
        f"**Overall gate:** {'PASS' if summary['overall_pass'] else 'FAIL'}",
        "",
        "## Scope & Disclosures",
        f"- Fixed bin-center symbolic reference on fresh seeds using the J190 generator `{cfg['seeds']}` (`{cfg['test_total']}` starts each, `{cfg['test_per_plan']}` per hidden plan).",
        f"- Primary resolution: `{cfg['primary_bins']}` equal-width bins per axis (`x, y` mod `2*pi`). Diagnostic only: `{cfg['diagnostic_bins']}`.",
        "- Axis-specific fixed lexicon bijection; decoded strictly to bin centers. Picker receives only start/goal word strings, lexicon, supplied J183 dynamics, 16 action strings, and random tie order.",
        "- This is neither a mathematical upper bound nor language learning. Misses from fixed bin-center decoding do not prove irreducible ambiguity.",
        "",
        "## Per-Seed Results",
        "",
        "| Seed | Method | Success | Misses | Hidden Top-1 | Ties | Rev Agree | Distinct Pairs | Conflicting |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sr in summary["per_seed"]:
        for m in METHODS:
            ms = sr["methods"][m]
            rev = f"{sr['reverse_agreements'][m]}/{ms['total']}" if m in sr["reverse_agreements"] else "-"
            if m in sr["pair_stats"]:
                dp = str(sr["pair_stats"][m]["distinct_input_pairs"])
                cp = str(sr["pair_stats"][m]["conflicting_duplicate_pairs"])
            else:
                dp, cp = "-", "-"
            lines.append(
                f"| {sr['seed']} | {m} | "
                f"{ms['success_count']}/{ms['total']} ({100*ms['success_rate']:.2f}%) | "
                f"{ms['miss_count']} | "
                f"{ms['hidden_top1_count']}/{ms['total']} ({100*ms['hidden_top1_rate']:.2f}%) | "
                f"{ms['ties']} | {rev} | {dp} | {cp} |"
            )

    lines.extend([
        "",
        "## Pooled Results (3 seeds, 1536 queries)",
        "",
        "| Method | Success | Misses | Hidden Top-1 | Ties |",
        "|:---|---:|---:|---:|---:|",
    ])
    for m in METHODS:
        pm = summary["pooled"][m]
        lines.append(
            f"| {m} | "
            f"{pm['success_count']}/{pm['total']} ({100*pm['success_rate']:.2f}%) | "
            f"{pm['miss_count']} | "
            f"{pm['hidden_top1_count']}/{pm['total']} ({100*pm['hidden_top1_rate']:.2f}%) | "
            f"{pm['ties']} |"
        )

    lines.extend([
        "",
        "## Gate Summary",
    ])
    for sr in summary["per_seed"]:
        g = sr["gates"]
        lines.append(
            f"- Seed {sr['seed']}: {'PASS' if g['passed'] else 'FAIL'} "
            f"(balanced={g['balanced_split']}, oracle={g['oracle_perfect']}, "
            f"rev_identical={g['reverse_identical_all_res']}, "
            f"primary>=95%={g['primary_ge_95']}, "
            f"primary>=rolled+30pp={g['primary_beats_rolled_30pp']})"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="J191 word resolution symbolic reference")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write word-resolution.json and word-resolution.md",
    )
    args = parser.parse_args(argv)

    seed_records = [run_seed(seed) for seed in SEEDS]
    payload: dict[str, Any] = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "seeds": seed_records,
    }
    summary = summarize_and_gate(payload)
    payload["summary"] = summary

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "word-resolution.json").write_text(
        json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
    )
    (out_dir / "word-resolution.md").write_text(render_markdown(payload, summary))


if __name__ == "__main__":
    main()
