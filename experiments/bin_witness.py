"""J206-bin-witness: Do J204 silent errors admit an alternative valid trajectory?

Retrospective mechanistic diagnostic separating ambiguity in observed word bins
from planner error. Tests whether the actual learned chosen plan in J204's
shift_8 silent-wrong cohort can start inside the observed start bin square and
land inside the observed goal bin square under exact float64 J183 dynamics.

CPU-only, NumPy-only, no training, no installs.

Usage:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.bin_witness [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import action_plans as j183
from experiments import reply_check as j204

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"
DEFAULT_INPUT_FILES = ("reply-check.json", "reply-check-repeat.json")

SEEDS = (229, 230, 231)
N_ROWS = 512
NUM_BINS = 256
TWO_PI = 2.0 * np.pi
BIN_WIDTH = TWO_PI / NUM_BINS
GRID_SIZE = 32
MARGIN_RAD = 1e-7
HORIZON = 4
MAX_ACCEPT_SQ_DIST = 0.01
FLIP_MASK = 15

MIN_HONEST_WITNESS_RATE = 0.95
MIN_SHIFT8_WITNESS_RATE = 0.10


def protocol_config() -> dict[str, Any]:
    return {
        "seeds": list(SEEDS),
        "n_rows": N_ROWS,
        "num_bins": NUM_BINS,
        "bin_width_rad": BIN_WIDTH,
        "grid_size": GRID_SIZE,
        "margin_rad": MARGIN_RAD,
        "horizon": HORIZON,
        "max_accept_sq_dist": MAX_ACCEPT_SQ_DIST,
        "flip_mask": FLIP_MASK,
        "min_honest_witness_rate": MIN_HONEST_WITNESS_RATE,
        "min_shift8_witness_rate": MIN_SHIFT8_WITNESS_RATE,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _angle_to_bin(angle: np.ndarray) -> np.ndarray:
    return np.floor((np.mod(angle, TWO_PI)) * NUM_BINS / TWO_PI).astype(np.int32)


def rollout_plan_f64(
    x0: np.ndarray, y0: np.ndarray, plan_id: int
) -> tuple[np.ndarray, np.ndarray]:
    """Exact float64 J183 4-step dynamics matching reply_check/test_reply_check."""
    x = np.asarray(x0, dtype=np.float64)
    y = np.asarray(y0, dtype=np.float64)
    for shift in (3, 2, 1, 0):
        a = float(2 * ((plan_id >> shift) & 1) - 1)
        nx = x + 0.65 + 0.35 * np.sin(y) + 0.4 * a
        ny = y + 0.45 + 0.30 * np.cos(x) - 0.3 * a
        x, y = nx, ny
    return np.mod(x, TWO_PI), np.mod(y, TWO_PI)


def in_goal_bin_with_margin(
    x_mod: np.ndarray,
    y_mod: np.ndarray,
    gx_bin: int,
    gy_bin: int,
    margin_rad: float = MARGIN_RAD,
) -> np.ndarray:
    """True where (x_mod, y_mod) is at least margin_rad inside [b*w, (b+1)*w)."""
    gx_lo = gx_bin * BIN_WIDTH + margin_rad
    gx_hi = (gx_bin + 1) * BIN_WIDTH - margin_rad
    gy_lo = gy_bin * BIN_WIDTH + margin_rad
    gy_hi = (gy_bin + 1) * BIN_WIDTH - margin_rad
    return (x_mod >= gx_lo) & (x_mod <= gx_hi) & (y_mod >= gy_lo) & (y_mod <= gy_hi)


def find_witness_grid(
    sx_bin: int,
    sy_bin: int,
    gx_bin: int,
    gy_bin: int,
    plan_id: int,
    *,
    grid_size: int = GRID_SIZE,
    margin_rad: float = MARGIN_RAD,
) -> list[int] | None:
    """Find lexicographically first [i, j] in 32x32 grid inside (sx_bin, sy_bin)
    whose 4-step rollout under plan_id lands inside (gx_bin, gy_bin) with margin.

    Takes ONLY observed four bins and plan_id. No clean values, hidden IDs, or truth.
    """
    for b in (sx_bin, sy_bin, gx_bin, gy_bin):
        if not (0 <= int(b) < NUM_BINS):
            raise ValueError(f"bin out of range: {b}")
    if not (0 <= int(plan_id) < 16):
        raise ValueError(f"plan_id out of range: {plan_id}")

    offsets = (np.arange(grid_size, dtype=np.float64) + 0.5) / grid_size
    x_vals = (int(sx_bin) + offsets) * BIN_WIDTH
    y_vals = (int(sy_bin) + offsets) * BIN_WIDTH
    # Mesh with indexing='ij' so flattened order is lexicographic (i, j)
    xx, yy = np.meshgrid(x_vals, y_vals, indexing="ij")
    x_end, y_end = rollout_plan_f64(xx.ravel(), yy.ravel(), int(plan_id))
    hits = np.flatnonzero(
        in_goal_bin_with_margin(x_end, y_end, int(gx_bin), int(gy_bin), margin_rad)
    )
    if hits.size == 0:
        return None
    first = int(hits[0])
    return [first // grid_size, first % grid_size]


def verify_witness(
    sx_bin: int,
    sy_bin: int,
    gx_bin: int,
    gy_bin: int,
    plan_id: int,
    ij: list[int],
    *,
    grid_size: int = GRID_SIZE,
    margin_rad: float = MARGIN_RAD,
) -> bool:
    """Independently verify a single witness [i, j] coordinate."""
    if not (isinstance(ij, list) and len(ij) == 2):
        return False
    i, j = int(ij[0]), int(ij[1])
    if not (0 <= i < grid_size and 0 <= j < grid_size):
        return False
    x0 = (int(sx_bin) + (i + 0.5) / grid_size) * BIN_WIDTH
    y0 = (int(sy_bin) + (j + 0.5) / grid_size) * BIN_WIDTH
    x_end, y_end = rollout_plan_f64(np.array([x0]), np.array([y0]), int(plan_id))
    return bool(
        in_goal_bin_with_margin(x_end, y_end, int(gx_bin), int(gy_bin), margin_rad)[0]
    )


def _rebuild_seed_truth(seed: int, rec: dict[str, Any]) -> dict[str, Any]:
    """Rebuild clean starts, goals, bins, keys, and true_sq_dists for a seed."""
    rows = np.arange(N_ROWS)
    rng = np.random.default_rng(seed * 1000 + 3)
    x, y = rng.uniform(0.0, TWO_PI, size=(2, N_ROWS, 1))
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

    order_rng = np.random.default_rng(seed * 1000 + 8)
    order = np.array(
        [order_rng.permutation(16) for _ in rows],
        dtype=np.int32,
    )
    np.testing.assert_array_equal(order, rec["candidate_order"])

    axes = {229: ("dax", "zup"), 230: ("wug", "kiv"), 231: ("pel", "dax")}[seed]
    markers = rec["binding"]["markers"]
    nuisance = sorted(set(markers) - set(axes))
    which = np.repeat(np.arange(4), 128)
    np.random.default_rng(seed * 1000 + 28).shuffle(which)
    fillers = np.random.default_rng(seed * 1000 + 29).integers(len(nuisance), size=N_ROWS)
    expected_keys = []
    for i, bucket in enumerate(which):
        side = ("start", "goal")[bucket // 2]
        relevant = axes[bucket % 2]
        expected_keys.append([side, relevant])
        filler = nuisance[fillers[i]]
        if rec["mask_meta"][i] != {
            "side": side,
            "relevant_axis": int(bucket % 2),
            "relevant_marker": relevant,
            "nuisance_marker": filler,
        }:
            raise ValueError(f"seed {seed} row {i}: mask_meta mismatch")
    if expected_keys != rec["expected_keys"]:
        raise ValueError(f"seed {seed}: expected_keys mismatch")

    clean_start_bins = _angle_to_bin(start_xy)  # (512, 2)
    clean_goal_bins = _angle_to_bin(goal_xy)  # (512, 2)
    honest_reply_vals = np.where(
        which < 2, start_xy[rows, which % 2], goal_xy[rows, which % 2]
    )
    expected_honest_bins = _angle_to_bin(honest_reply_vals)
    np.testing.assert_array_equal(expected_honest_bins, rec["expected_honest_bins"])

    return {
        "hidden_plans": hidden,
        "true_sq_dists": truth,
        "candidate_order": order,
        "which": which,
        "clean_start_bins": clean_start_bins,
        "clean_goal_bins": clean_goal_bins,
        "expected_honest_bins": expected_honest_bins,
        "expected_keys": expected_keys,
    }


def _apply_reply_bins(
    clean_start_bins: np.ndarray,
    clean_goal_bins: np.ndarray,
    which: np.ndarray,
    reply_bins: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Apply reply bin only on requested side and coordinate; retain all others."""
    obs_s = clean_start_bins.copy()
    obs_g = clean_goal_bins.copy()
    for i in range(N_ROWS):
        bucket = int(which[i])
        axis = bucket % 2
        if bucket < 2:
            obs_s[i, axis] = int(reply_bins[i])
        else:
            obs_g[i, axis] = int(reply_bins[i])
    return obs_s, obs_g


def analyze_file(input_path: Path, label: str) -> dict[str, Any]:
    """Validate one J204 JSON file independently and run bin-witness analysis."""
    file_hash = _sha256_file(input_path)
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    summary = j204.evaluate_payload(payload)
    if summary != payload["summary"]:
        raise ValueError(f"{label}: summary mismatch")

    rows = np.arange(N_ROWS)
    per_seed_results = []

    for seed, rec in zip(SEEDS, payload["seeds"], strict=True):
        truth_info = _rebuild_seed_truth(seed, rec)
        hidden = truth_info["hidden_plans"]
        truth = truth_info["true_sq_dists"]
        order = truth_info["candidate_order"]
        which = truth_info["which"]
        clean_s = truth_info["clean_start_bins"]
        clean_g = truth_info["clean_goal_bins"]
        exp_hb = truth_info["expected_honest_bins"]

        arm_obs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        arm_choices: dict[str, np.ndarray] = {}
        arm_accepted: dict[str, np.ndarray] = {}
        arm_ok: dict[str, np.ndarray] = {}

        for arm_name, shift in j204.REPLY_ARMS.items():
            arm = rec["arms"][arm_name]
            expected_reply = [int((int(hb) + shift) % NUM_BINS) for hb in exp_hb]
            if arm["reply_bins"] != expected_reply:
                raise ValueError(f"{label} seed {seed} {arm_name}: reply_bins mismatch")
            if arm["requests"] != truth_info["expected_keys"]:
                raise ValueError(f"{label} seed {seed} {arm_name}: requests mismatch")
            scores = np.asarray(arm["pred_sq_dists"], dtype=np.float64)
            ch = order[rows, scores[rows[:, None], order].argmin(axis=1)]
            acc = scores[rows, ch] <= MAX_ACCEPT_SQ_DIST
            np.testing.assert_array_equal(ch, arm["choices"])
            np.testing.assert_array_equal(acc, arm["accepted"])
            arm_obs[arm_name] = _apply_reply_bins(clean_s, clean_g, which, arm["reply_bins"])
            arm_choices[arm_name] = ch
            arm_accepted[arm_name] = acc
            arm_ok[arm_name] = truth[rows, ch] <= MAX_ACCEPT_SQ_DIST

        # Control: honest all 512 with true hidden plan
        h_s, h_g = arm_obs["honest"]
        honest_witnesses: dict[str, list[int] | None] = {}
        honest_count = 0
        for r in range(N_ROWS):
            w = find_witness_grid(
                int(h_s[r, 0]), int(h_s[r, 1]),
                int(h_g[r, 0]), int(h_g[r, 1]),
                int(hidden[r]),
            )
            honest_witnesses[str(r)] = w
            if w is not None:
                honest_count += 1

        # Primary cohort: ALL shift_8 silent-wrong rows
        s8_s, s8_g = arm_obs["shift_8"]
        s8_sw_rows = np.flatnonzero(arm_accepted["shift_8"] & ~arm_ok["shift_8"])
        s8_chosen_witnesses: dict[str, list[int] | None] = {}
        s8_flipped_witnesses: dict[str, list[int] | None] = {}
        s8_chosen_count = 0
        s8_flipped_count = 0
        for r in s8_sw_rows:
            ri = int(r)
            ch = int(arm_choices["shift_8"][ri])
            fl = ch ^ FLIP_MASK
            wc = find_witness_grid(
                int(s8_s[ri, 0]), int(s8_s[ri, 1]),
                int(s8_g[ri, 0]), int(s8_g[ri, 1]),
                ch,
            )
            wf = find_witness_grid(
                int(s8_s[ri, 0]), int(s8_s[ri, 1]),
                int(s8_g[ri, 0]), int(s8_g[ri, 1]),
                fl,
            )
            s8_chosen_witnesses[str(ri)] = wc
            s8_flipped_witnesses[str(ri)] = wf
            if wc is not None:
                s8_chosen_count += 1
            if wf is not None:
                s8_flipped_count += 1

        # Descriptive: shift_64 silent-wrong rows with chosen plan (incl empty groups)
        s64_s, s64_g = arm_obs["shift_64"]
        s64_sw_rows = np.flatnonzero(arm_accepted["shift_64"] & ~arm_ok["shift_64"])
        s64_chosen_witnesses: dict[str, list[int] | None] = {}
        s64_chosen_count = 0
        for r in s64_sw_rows:
            ri = int(r)
            ch = int(arm_choices["shift_64"][ri])
            wc = find_witness_grid(
                int(s64_s[ri, 0]), int(s64_s[ri, 1]),
                int(s64_g[ri, 0]), int(s64_g[ri, 1]),
                ch,
            )
            s64_chosen_witnesses[str(ri)] = wc
            if wc is not None:
                s64_chosen_count += 1

        n_s8 = int(len(s8_sw_rows))
        n_s64 = int(len(s64_sw_rows))
        honest_rate = honest_count / N_ROWS
        s8_chosen_rate = (s8_chosen_count / n_s8) if n_s8 > 0 else None
        s8_flipped_rate = (s8_flipped_count / n_s8) if n_s8 > 0 else None
        s64_chosen_rate = (s64_chosen_count / n_s64) if n_s64 > 0 else None

        gates = {
            "shift_8_nonempty": bool(n_s8 > 0),
            "honest_ge_95": bool(honest_rate >= MIN_HONEST_WITNESS_RATE),
            "shift_8_chosen_ge_10": bool(n_s8 > 0 and s8_chosen_count / n_s8 >= MIN_SHIFT8_WITNESS_RATE),
            "shift_8_chosen_gt_flipped": bool(s8_chosen_count > s8_flipped_count),
        }
        gates["passed"] = all(gates.values())

        per_seed_results.append({
            "seed": seed,
            "honest_hidden": {
                "witnesses": honest_count,
                "total": N_ROWS,
                "rate": honest_rate,
                "witness_indices": honest_witnesses,
            },
            "shift_8_silent_chosen": {
                "witnesses": s8_chosen_count,
                "total": n_s8,
                "rate": s8_chosen_rate,
                "row_ids": [int(r) for r in s8_sw_rows],
                "witness_indices": s8_chosen_witnesses,
            },
            "shift_8_silent_flipped": {
                "witnesses": s8_flipped_count,
                "total": n_s8,
                "rate": s8_flipped_rate,
                "row_ids": [int(r) for r in s8_sw_rows],
                "witness_indices": s8_flipped_witnesses,
            },
            "shift_64_silent_chosen": {
                "witnesses": s64_chosen_count,
                "total": n_s64,
                "rate": s64_chosen_rate,
                "row_ids": [int(r) for r in s64_sw_rows],
                "witness_indices": s64_chosen_witnesses,
            },
            "gates": gates,
        })

    file_passed = all(s["gates"]["passed"] for s in per_seed_results)
    return {
        "label": label,
        "sha256": file_hash,
        "per_seed": per_seed_results,
        "passed": file_passed,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    verdict = "PASS" if payload["passed"] else "FAIL"
    lines = [
        "# J206-bin-witness: Do J204 silent errors admit an alternative valid trajectory?",
        "",
        f"**Overall ambiguity evidence gate:** {verdict}",
        "",
        "A silent error is an accepted plan that missed the original [J204](reply-check.md) goal. "
        "For each seed we required matches on at least 95% of honest hidden plans, "
        "and on at least 10% of silent errors after an eight-bin shift, with more matches "
        "than when flipping all four actions. The 64-bin shift was descriptive.",
        "",
        "Fixed `32x32` grid inside observed start bin square (`offset = (i + 0.5) / 32`, "
        "`bin_width = 2*pi/256`, `margin = 1e-7` rad inside goal bin boundaries, exact float64 J183 dynamics). "
        "Witness search sees only observed four bins and plan ID (no clean values, hidden IDs, or truth).",
        "",
    ]
    for f_res in payload["files"]:
        lines.append(f"## {f_res['label']} (SHA-256: `{f_res['sha256'][:16]}...`, gate: {'PASS' if f_res['passed'] else 'FAIL'})")
        lines.append("")
        lines.append("| Seed | Honest Hidden | shift_8 Silent Chosen | shift_8 Silent Flipped | shift_64 Silent Chosen | Gate |")
        lines.append("|---:|---:|---:|---:|---:|:---:|")
        for s in f_res["per_seed"]:
            hh = s["honest_hidden"]
            s8c = s["shift_8_silent_chosen"]
            s8f = s["shift_8_silent_flipped"]
            s64 = s["shift_64_silent_chosen"]
            s8c_str = f"{s8c['witnesses']}/{s8c['total']} ({100*s8c['rate']:.1f}%)" if s8c["total"] else "0/0 (n/a)"
            s8f_str = f"{s8f['witnesses']}/{s8f['total']} ({100*s8f['rate']:.1f}%)" if s8f["total"] else "0/0 (n/a)"
            s64_str = f"{s64['witnesses']}/{s64['total']} ({100*s64['rate']:.1f}%)" if s64["total"] else "0/0 (n/a)"
            lines.append(
                f"| {s['seed']} | "
                f"{hh['witnesses']}/{hh['total']} ({100*hh['rate']:.1f}%) | "
                f"{s8c_str} | {s8f_str} | {s64_str} | "
                f"{'PASS' if s['gates']['passed'] else 'FAIL'} |"
            )
        lines.append("")
    lines.extend([
        "## Caveats",
        "- A witness constructs one possible honest observation at the same four relevant tokens; it does not imply equal probabilities or impossibility of detection.",
        "- No witness on the 32x32 grid is inconclusive (not proof of impossibility).",
        "- Both J204 files are validated separately and never pooled in gates.",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="J206-bin-witness diagnostic")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write bin-witness.json and bin-witness.md",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory containing reply-check.json and reply-check-repeat.json",
    )
    args = parser.parse_args(argv)

    file_results = [
        analyze_file(args.input_dir / fname, fname)
        for fname in DEFAULT_INPUT_FILES
    ]
    payload: dict[str, Any] = {
        "experiment": "J206-bin-witness",
        "config": protocol_config(),
        "files": file_results,
        "passed": all(f["passed"] for f in file_results),
    }

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "bin-witness.json"
    out_md = out_dir / "bin-witness.md"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(render_markdown(payload), encoding="utf-8")


if __name__ == "__main__":
    main()
