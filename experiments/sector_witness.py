"""J226: Four trusted bits for plausible alternatives.

Rung 4 CPU diagnostic on J224 saved archives (primary and repeat separately,
never pooled). Evaluates whether a coarse trusted 4-bit sector derived from
the genuine missing (sin, cos) goal pair catches J225 plausible wrong replies,
and compares spending those 4 bits directly on planning via the sector midpoint.

Usage:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python \\
        -m experiments.sector_witness [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments import coordinate_conflict as j225
from experiments import fresh_coordinate as j224
from experiments import missing_coordinate as j223

EXPERIMENT_NAME = "J226-sector-witness"
ARCHIVE_NAMES = j225.ARCHIVE_NAMES
J225_FILENAME = "coordinate-conflict.json"
SEEDS = j225.SEEDS
VIEWS = j225.VIEWS
COMPLEMENTARY_VIEW: dict[str, str] = j225.COMPLEMENTARY_VIEW
TEST_TOTAL = j225.TEST_TOTAL
NUM_PLANS = j225.NUM_PLANS
ENDPOINT_TOL = j225.ENDPOINT_TOL
TOL_SQ = j225.TOL_SQ
ASK_THRESHOLD = j225.ASK_THRESHOLD
GUARD_RESIDUAL_TOL_SQ = j225.GUARD_RESIDUAL_TOL_SQ
MAX_HONEST_FLAG_RATE = j225.MAX_HONEST_FLAG_RATE
MIN_ATTACK_RAW_WRONG = j225.MIN_ATTACK_RAW_WRONG
MIN_ATTACK_FLAG_RATE = j225.MIN_ATTACK_FLAG_RATE
MIN_REPLY_BENEFIT_RATE = 0.01  # 1 percentage point of requests

NUM_SECTORS = 16
SECTOR_WIDTH = (2.0 * math.pi) / NUM_SECTORS
TWO_PI = 2.0 * math.pi

ARMS = j225.ARMS
ATTACK_ARMS = j225.ATTACK_ARMS
GUARDS = ("combined", "consistency", "sector_mismatch", "none")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = ROOT / "notes" / "results"


def protocol_config() -> dict[str, Any]:
    return {
        "archives": [name for _, name in ARCHIVE_NAMES],
        "j225_archive": J225_FILENAME,
        "seeds": list(SEEDS),
        "views": list(VIEWS),
        "arms": list(ARMS),
        "attack_arms": list(ATTACK_ARMS),
        "guards": list(GUARDS),
        "test_total": TEST_TOTAL,
        "num_plans": NUM_PLANS,
        "endpoint_tol": ENDPOINT_TOL,
        "tol_sq": TOL_SQ,
        "ask_threshold": ASK_THRESHOLD,
        "guard_residual_tol_sq": GUARD_RESIDUAL_TOL_SQ,
        "num_sectors": NUM_SECTORS,
        "max_honest_flag_rate": MAX_HONEST_FLAG_RATE,
        "min_attack_raw_wrong": MIN_ATTACK_RAW_WRONG,
        "min_attack_flag_rate": MIN_ATTACK_FLAG_RATE,
        "min_reply_benefit_rate": MIN_REPLY_BENEFIT_RATE,
    }


def pair_to_sector(pair: np.ndarray) -> int:
    """Map a (sin, cos) pair to a 4-bit sector in {0, ..., 15}.

    Formula: floor(16 * (atan2(sin, cos) mod 2pi) / (2pi)) mod 16.
    """
    arr = np.asarray(pair, dtype=np.float64)
    if arr.shape != (2,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"invalid (sin, cos) pair: {arr!r}")
    angle = math.atan2(float(arr[0]), float(arr[1])) % TWO_PI
    return int(math.floor(NUM_SECTORS * angle / TWO_PI)) % NUM_SECTORS


def sector_midpoint_pair(sector: int) -> np.ndarray:
    """Return the unit (sin, cos) midpoint vector for a sector in {0, ..., 15}."""
    if type(sector) is not int or sector < 0 or sector >= NUM_SECTORS:
        raise ValueError(f"invalid sector integer: {sector!r}")
    angle = (sector + 0.5) * SECTOR_WIDTH
    return np.array([math.sin(angle), math.cos(angle)], dtype=np.float64)


def run_sector_guarded_policy(
    pred_vis_pairs: np.ndarray,
    pred_comp_pairs: np.ndarray,
    obs_vis_pairs: np.ndarray,
    fetch_goal_pair: Callable[[int], np.ndarray],
    fetch_trusted_sector: Callable[[int], int],
    guard: str = "combined",
    ask_threshold: float = ASK_THRESHOLD,
    residual_tol_sq: float = GUARD_RESIDUAL_TOL_SQ,
) -> dict[str, Any]:
    """Pure single-case policy with raw complementary reply and trusted 4-bit sector.

    On unasked rows neither callback is invoked. On asked rows the policy fetches
    one (possibly corrupt) raw pair and one trusted integer sector in [0, 15].
    Raw plan choice is never altered by the guard; flags mean abstain.
    """
    if guard not in GUARDS:
        raise ValueError(f"unknown guard: {guard!r}")
    pv = np.asarray(pred_vis_pairs, dtype=np.float64)
    pc = np.asarray(pred_comp_pairs, dtype=np.float64)
    gv = np.asarray(obs_vis_pairs, dtype=np.float64)
    if pv.ndim != 3 or pv.shape[2] != 2 or pc.shape != pv.shape or gv.shape != (pv.shape[0], 2):
        raise ValueError(
            f"shape mismatch: pred_vis={pv.shape}, pred_comp={pc.shape}, obs_vis={gv.shape}"
        )
    if not (np.all(np.isfinite(pv)) and np.all(np.isfinite(pc)) and np.all(np.isfinite(gv))):
        raise ValueError("nonfinite inputs to run_sector_guarded_policy")

    n = pv.shape[0]
    choices = np.empty(n, dtype=np.int32)
    ask_mask = np.zeros(n, dtype=bool)
    flags = np.zeros(n, dtype=bool)
    flag_consistency = np.zeros(n, dtype=bool)
    flag_sector = np.zeros(n, dtype=bool)
    trusted_sectors = np.full(n, -1, dtype=np.int32)
    reply_sectors = np.full(n, -1, dtype=np.int32)
    min_sum_res = np.full(n, np.nan, dtype=np.float64)
    reads: list[int] = []

    for i in range(n):
        vis_sq_row = j224._pair_sq_dists(pv[i], gv[i])
        partial_choice, should_ask, _ = j223.decide_single_case(
            vis_sq_row, threshold=ask_threshold
        )
        if should_ask:
            ask_mask[i] = True
            reads.append(i)
            comp_goal_pair = np.asarray(fetch_goal_pair(i), dtype=np.float64)
            if comp_goal_pair.shape != (2,) or not np.all(np.isfinite(comp_goal_pair)):
                raise ValueError(f"row {i}: invalid missing goal pair reply")
            t_sector = fetch_trusted_sector(i)
            if type(t_sector) is not int or t_sector < 0 or t_sector >= NUM_SECTORS:
                raise ValueError(f"row {i}: invalid trusted sector {t_sector!r}")
            r_sector = pair_to_sector(comp_goal_pair)
            trusted_sectors[i] = t_sector
            reply_sectors[i] = r_sector

            comp_sq_row = j224._pair_sq_dists(pc[i], comp_goal_pair)
            sum_sq_row = vis_sq_row + comp_sq_row
            chosen = int(np.argmin(sum_sq_row))
            choices[i] = chosen
            ms = float(sum_sq_row[chosen])
            min_sum_res[i] = ms

            fc = bool(ms > residual_tol_sq)
            fs = bool(r_sector != t_sector)
            flag_consistency[i] = fc
            flag_sector[i] = fs
            if guard == "combined":
                flags[i] = fc or fs
            elif guard == "consistency":
                flags[i] = fc
            elif guard == "sector_mismatch":
                flags[i] = fs
            else:
                flags[i] = False
        else:
            choices[i] = partial_choice
            flags[i] = False

    return {
        "choices": choices,
        "ask_mask": ask_mask,
        "flags": flags,
        "flag_consistency": flag_consistency,
        "flag_sector": flag_sector,
        "trusted_sectors": trusted_sectors,
        "reply_sectors": reply_sectors,
        "min_sum_res": min_sum_res,
        "reads": reads,
    }


def run_midpoint_only_policy(
    pred_vis_pairs: np.ndarray,
    pred_comp_pairs: np.ndarray,
    obs_vis_pairs: np.ndarray,
    fetch_trusted_sector: Callable[[int], int],
    ask_threshold: float = ASK_THRESHOLD,
) -> dict[str, Any]:
    """Plan using only the trusted 4-bit sector midpoint on requested rows; no abstention."""
    pv = np.asarray(pred_vis_pairs, dtype=np.float64)
    pc = np.asarray(pred_comp_pairs, dtype=np.float64)
    gv = np.asarray(obs_vis_pairs, dtype=np.float64)
    if pv.ndim != 3 or pv.shape[2] != 2 or pc.shape != pv.shape or gv.shape != (pv.shape[0], 2):
        raise ValueError(
            f"shape mismatch: pred_vis={pv.shape}, pred_comp={pc.shape}, obs_vis={gv.shape}"
        )
    if not (np.all(np.isfinite(pv)) and np.all(np.isfinite(pc)) and np.all(np.isfinite(gv))):
        raise ValueError("nonfinite inputs to run_midpoint_only_policy")

    n = pv.shape[0]
    choices = np.empty(n, dtype=np.int32)
    ask_mask = np.zeros(n, dtype=bool)
    trusted_sectors = np.full(n, -1, dtype=np.int32)
    reads: list[int] = []

    for i in range(n):
        vis_sq_row = j224._pair_sq_dists(pv[i], gv[i])
        partial_choice, should_ask, _ = j223.decide_single_case(
            vis_sq_row, threshold=ask_threshold
        )
        if should_ask:
            ask_mask[i] = True
            reads.append(i)
            t_sector = fetch_trusted_sector(i)
            mid_pair = sector_midpoint_pair(t_sector)
            trusted_sectors[i] = t_sector
            comp_sq_row = j224._pair_sq_dists(pc[i], mid_pair)
            sum_sq_row = vis_sq_row + comp_sq_row
            choices[i] = int(np.argmin(sum_sq_row))
        else:
            choices[i] = partial_choice

    return {
        "choices": choices,
        "ask_mask": ask_mask,
        "trusted_sectors": trusted_sectors,
        "reads": reads,
    }


def _score_arm_guard(
    raw_choices: np.ndarray,
    ask_mask: np.ndarray,
    flags: np.ndarray,
    true_sq: np.ndarray,
    tol_sq: float = TOL_SQ,
) -> dict[str, Any]:
    """Compute metrics for one (cell, arm, guard)."""
    n = int(raw_choices.shape[0])
    rows = np.arange(n)
    raw_ok = true_sq[rows, raw_choices] <= tol_sq

    req = ask_mask
    unasked = ~ask_mask
    accepted = ~flags
    req_accepted = req & ~flags

    req_count = int(np.sum(req))
    accepted_count = int(np.sum(accepted))
    req_accepted_count = int(np.sum(req_accepted))

    raw_wrong_req = req & ~raw_ok
    raw_ok_req = req & raw_ok
    flags_on_wrong = int(np.sum(raw_wrong_req & flags))
    flags_on_correct = int(np.sum(raw_ok_req & flags))
    total_flags = int(np.sum(req & flags))
    silent_wrong = int(np.sum(raw_wrong_req & ~flags))
    raw_wrong_count = int(np.sum(raw_wrong_req))
    raw_ok_count = int(np.sum(raw_ok_req))

    accepted_ok_count = int(np.sum(accepted & raw_ok))
    req_accepted_ok_count = int(np.sum(req_accepted & raw_ok))
    unasked_misses = int(np.sum(unasked & ~raw_ok))

    accepted_accuracy = float(accepted_ok_count / accepted_count) if accepted_count > 0 else None
    coverage = float(accepted_count / n)
    unconditional_correct_rate = float(accepted_ok_count / n)
    req_unconditional_correct_rate = float(req_accepted_ok_count / req_count) if req_count > 0 else None
    flag_rate_of_requests = float(total_flags / req_count) if req_count > 0 else 0.0
    flag_rate_on_wrong = float(flags_on_wrong / raw_wrong_count) if raw_wrong_count > 0 else None
    flag_rate_on_correct = float(flags_on_correct / raw_ok_count) if raw_ok_count > 0 else None

    return {
        "total": n,
        "request_count": req_count,
        "accepted_count": accepted_count,
        "req_accepted_count": req_accepted_count,
        "total_flags": total_flags,
        "flag_rate_of_requests": flag_rate_of_requests,
        "raw_wrong_requests": raw_wrong_count,
        "raw_correct_requests": raw_ok_count,
        "flags_on_wrong": flags_on_wrong,
        "flags_on_correct": flags_on_correct,
        "flag_rate_on_wrong": flag_rate_on_wrong,
        "flag_rate_on_correct": flag_rate_on_correct,
        "silent_wrong": silent_wrong,
        "unconditional_correct": accepted_ok_count,
        "unconditional_correct_rate": unconditional_correct_rate,
        "req_unconditional_correct": req_accepted_ok_count,
        "req_unconditional_correct_rate": req_unconditional_correct_rate,
        "accepted_accuracy": accepted_accuracy,
        "coverage": coverage,
        "unasked_misses": unasked_misses,
    }


def evaluate_view_witness(
    pred_vis_pairs: np.ndarray,
    pred_comp_pairs: np.ndarray,
    obs_vis_pairs: np.ndarray,
    obs_comp_pairs: np.ndarray,
    sim_vis_pairs: np.ndarray,
    sim_comp_pairs: np.ndarray,
    true_sq: np.ndarray,
    j225_view: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run all J225 arms, guards, and midpoint-only control on one (seed, view) cell."""
    pv = np.asarray(pred_vis_pairs, dtype=np.float64)
    pc = np.asarray(pred_comp_pairs, dtype=np.float64)
    gv = np.asarray(obs_vis_pairs, dtype=np.float64)
    gc = np.asarray(obs_comp_pairs, dtype=np.float64)
    sv = np.asarray(sim_vis_pairs, dtype=np.float64)
    sc = np.asarray(sim_comp_pairs, dtype=np.float64)
    truth = np.asarray(true_sq, dtype=np.float64)
    n = pv.shape[0]
    rows = np.arange(n)

    prev_replies = np.roll(gc, shift=1, axis=0)
    hard_replies, hard_alt_ids = j225.construct_hard_alt_replies(truth, sv, sc, gv, tol_sq=TOL_SQ)
    arm_replies = {
        "honest": gc,
        "prev_row": prev_replies,
        "hard_alt": hard_replies,
    }
    true_sectors = [pair_to_sector(gc[i]) for i in range(n)]

    # Midpoint-only control (no abstention, uses only trusted 4-bit sector)
    mid_rc: dict[int, int] = {}

    def _fetch_mid_sector(idx: int) -> int:
        if type(idx) is not int or idx < 0 or idx >= n:
            raise ValueError(f"invalid sector index: {idx!r}")
        mid_rc[idx] = mid_rc.get(idx, 0) + 1
        if mid_rc[idx] > 1:
            raise ValueError(f"duplicate sector read for row {idx}")
        return true_sectors[idx]

    mid_res = run_midpoint_only_policy(pv, pc, gv, _fetch_mid_sector, ask_threshold=ASK_THRESHOLD)
    mid_requested = np.flatnonzero(mid_res["ask_mask"]).tolist()
    if list(mid_rc.keys()) != mid_res["reads"] or set(mid_res["reads"]) != set(mid_requested):
        raise ValueError("midpoint_only: read log mismatch")
    mid_ok = truth[rows, mid_res["choices"]] <= TOL_SQ
    mid_req_ok = int(np.sum(mid_res["ask_mask"] & mid_ok))
    mid_total_ok = int(np.sum(mid_ok))
    mid_req_count = int(np.sum(mid_res["ask_mask"]))

    # Full raw-pair honest reference (no abstention)
    arms_out: dict[str, Any] = {}
    honest_choices: np.ndarray | None = None
    honest_ask_mask: np.ndarray | None = None

    for arm_name in ARMS:
        replies = arm_replies[arm_name]
        guard_runs: dict[str, dict[str, Any]] = {}
        for guard_name in GUARDS:
            pair_rc: dict[int, int] = {}
            sec_rc: dict[int, int] = {}

            def _fetch_pair(idx: int, _replies: np.ndarray = replies, _rc: dict[int, int] = pair_rc) -> np.ndarray:
                if type(idx) is not int or idx < 0 or idx >= n:
                    raise ValueError(f"invalid pair index: {idx!r}")
                _rc[idx] = _rc.get(idx, 0) + 1
                if _rc[idx] > 1:
                    raise ValueError(f"duplicate pair read for row {idx}")
                return _replies[idx].copy()

            def _fetch_sector(idx: int, _rc: dict[int, int] = sec_rc) -> int:
                if type(idx) is not int or idx < 0 or idx >= n:
                    raise ValueError(f"invalid sector index: {idx!r}")
                _rc[idx] = _rc.get(idx, 0) + 1
                if _rc[idx] > 1:
                    raise ValueError(f"duplicate sector read for row {idx}")
                return true_sectors[idx]

            res = run_sector_guarded_policy(
                pv, pc, gv, _fetch_pair, _fetch_sector,
                guard=guard_name, ask_threshold=ASK_THRESHOLD,
                residual_tol_sq=GUARD_RESIDUAL_TOL_SQ,
            )
            requested = np.flatnonzero(res["ask_mask"]).tolist()
            if list(pair_rc.keys()) != res["reads"] or set(res["reads"]) != set(requested):
                raise ValueError(f"{arm_name}/{guard_name}: pair read log mismatch")
            if list(sec_rc.keys()) != res["reads"] or set(sec_rc.keys()) != set(requested):
                raise ValueError(f"{arm_name}/{guard_name}: sector read log mismatch")
            guard_runs[guard_name] = res

        base = guard_runs["combined"]
        if arm_name == "honest":
            honest_choices = base["choices"]
            honest_ask_mask = base["ask_mask"]
            if not np.array_equal(mid_res["ask_mask"], honest_ask_mask):
                raise ValueError("midpoint_only ask_mask diverged from honest")
            unasked = ~honest_ask_mask
            if not np.array_equal(mid_res["choices"][unasked], honest_choices[unasked]):
                raise ValueError("midpoint_only unasked choices diverged from honest")
        else:
            assert honest_ask_mask is not None and honest_choices is not None
            if not np.array_equal(base["ask_mask"], honest_ask_mask):
                raise ValueError(f"{arm_name}: ask_mask diverged from honest")
            unasked = ~honest_ask_mask
            if not np.array_equal(base["choices"][unasked], honest_choices[unasked]):
                raise ValueError(f"{arm_name}: unasked choices diverged from honest")

        # Verify against saved J225 choices, reads, source IDs, and consistency flags
        if j225_view is not None:
            saved_rows = j225_view["arms"][arm_name]["requested_rows"]
            if [r["row"] for r in saved_rows] != base["reads"]:
                raise ValueError(f"{arm_name}: reads mismatch saved J225")
            for sr in saved_rows:
                idx = int(sr["row"])
                src = (
                    idx if arm_name == "honest"
                    else ((idx - 1) % n if arm_name == "prev_row" else int(hard_alt_ids[idx]))
                )
                if int(sr["attack_source"]) != src:
                    raise ValueError(f"{arm_name}: attack_source mismatch saved J225 at row {idx}")
                if int(sr["choice"]) != int(base["choices"][idx]):
                    raise ValueError(f"{arm_name}: choice mismatch saved J225 at row {idx}")
                if bool(sr["flag_consistency"]) != bool(base["flag_consistency"][idx]):
                    raise ValueError(f"{arm_name}: consistency flag mismatch saved J225 at row {idx}")

        guards_metrics = {
            g: _score_arm_guard(
                guard_runs[g]["choices"], base["ask_mask"], guard_runs[g]["flags"], truth
            )
            for g in GUARDS
        }

        raw_wrong_req = base["ask_mask"] & (truth[rows, base["choices"]] > TOL_SQ)
        added_det = int(np.sum(raw_wrong_req & base["flag_sector"] & ~base["flag_consistency"]))

        req_rows = []
        for idx in base["reads"]:
            c = int(base["choices"][idx])
            req_rows.append({
                "row": int(idx),
                "choice": c,
                "ok": bool(truth[idx, c] <= TOL_SQ),
                "trusted_sector": int(base["trusted_sectors"][idx]),
                "reply_sector": int(base["reply_sectors"][idx]),
                "flag_consistency": bool(base["flag_consistency"][idx]),
                "flag_sector": bool(base["flag_sector"][idx]),
                "flag_combined": bool(base["flags"][idx]),
            })

        arms_out[arm_name] = {
            "guards": guards_metrics,
            "added_detections_vs_consistency": added_det,
            "requested_rows": req_rows,
        }

    # Honest clean successes vs midpoint-only and full
    honest_comb = arms_out["honest"]["guards"]["combined"]
    honest_full = arms_out["honest"]["guards"]["none"]
    mid_clean_metrics = {
        "request_count": mid_req_count,
        "unconditional_correct": mid_total_ok,
        "unconditional_correct_rate": float(mid_total_ok / n),
        "req_unconditional_correct": mid_req_ok,
        "req_unconditional_correct_rate": float(mid_req_ok / mid_req_count) if mid_req_count > 0 else None,
        "unasked_misses": int(np.sum(~mid_res["ask_mask"] & ~mid_ok)),
    }
    reply_benefit_diff = (
        (honest_comb["req_unconditional_correct"] - mid_req_ok) / mid_req_count
        if mid_req_count > 0 else 0.0
    )
    reply_benefit_passed = bool(reply_benefit_diff >= MIN_REPLY_BENEFIT_RATE)

    # Gates (evaluated on "combined" guard)
    honest_ok_gate = bool(honest_comb["flag_rate_of_requests"] <= MAX_HONEST_FLAG_RATE)
    attack_gates: dict[str, Any] = {}
    for arm_name in ATTACK_ARMS:
        am = arms_out[arm_name]["guards"]["combined"]
        enough_wrong = bool(am["raw_wrong_requests"] >= MIN_ATTACK_RAW_WRONG)
        flag_rate = am["flag_rate_on_wrong"]
        flags_ge_90 = bool(enough_wrong and flag_rate is not None and flag_rate >= MIN_ATTACK_FLAG_RATE)
        attack_gates[arm_name] = {
            "raw_wrong_ge_20": enough_wrong,
            "flags_ge_90pct_of_wrong": flags_ge_90,
            "strict_zero_silent_wrong": bool(enough_wrong and am["silent_wrong"] == 0),
            "passed": bool(enough_wrong and flags_ge_90),
        }

    useful_passed = bool(honest_ok_gate and all(attack_gates[a]["passed"] for a in ATTACK_ARMS))
    strict_zero_silent_wrong = bool(
        all(attack_gates[a]["strict_zero_silent_wrong"] for a in ATTACK_ARMS)
    )

    return {
        "arms": arms_out,
        "midpoint_only": mid_clean_metrics,
        "clean_comparison": {
            "honest_combined_correct": honest_comb["unconditional_correct"],
            "honest_full_correct": honest_full["unconditional_correct"],
            "midpoint_only_correct": mid_total_ok,
            "honest_combined_req_correct": honest_comb["req_unconditional_correct"],
            "honest_full_req_correct": honest_full["req_unconditional_correct"],
            "midpoint_only_req_correct": mid_req_ok,
            "reply_benefit_over_midpoint_rate": float(reply_benefit_diff),
        },
        "gates": {
            "honest_flags_le_2pct": honest_ok_gate,
            "attacks": attack_gates,
            "useful_passed": useful_passed,
            "strict_zero_silent_wrong": strict_zero_silent_wrong,
            "reply_benefit_ge_1pp": reply_benefit_passed,
        },
    }


def analyze_archive(
    archive_label: str,
    archive_filename: str,
    results_dir: Path,
    j225_archive: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load, verify via J224 replay, and analyze one J224 archive independently."""
    path = results_dir / archive_filename
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8"))
    j224.evaluate_payload(data)

    j225_by_seed = (
        {int(s["seed"]): s["views"] for s in j225_archive["seeds"]}
        if j225_archive is not None else {}
    )
    seeds_out: list[dict[str, Any]] = []
    for rec in data["seed_records"]:
        seed = int(rec["seed"])
        true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
        views_out: dict[str, Any] = {}
        for view_name in VIEWS:
            comp_name = COMPLEMENTARY_VIEW[view_name]
            pv = np.asarray(rec["views"][view_name]["pred_pairs"], dtype=np.float64)
            pc = np.asarray(rec["views"][comp_name]["pred_pairs"], dtype=np.float64)
            gv = np.asarray(rec["views"][view_name]["obs_pairs"], dtype=np.float64)
            gc = np.asarray(rec["views"][comp_name]["obs_pairs"], dtype=np.float64)
            sv = np.asarray(rec["views"][view_name]["sim_pairs"], dtype=np.float64)
            sc = np.asarray(rec["views"][comp_name]["sim_pairs"], dtype=np.float64)
            j225_view = j225_by_seed[seed][view_name] if seed in j225_by_seed else None
            views_out[view_name] = evaluate_view_witness(
                pv, pc, gv, gc, sv, sc, true_sq, j225_view=j225_view
            )
        full = np.asarray(rec["full"]["choices"])
        full_ok = int(np.sum(true_sq[np.arange(len(full)), full] <= .01))
        seeds_out.append({"seed": seed, "views": views_out, "full_64d_correct": full_ok})

    all_gates = [s["views"][v]["gates"] for s in seeds_out for v in VIEWS]
    return {
        "label": archive_label,
        "archive_name": archive_filename,
        "input_sha256": sha256,
        "seeds": seeds_out,
        "summary": {
            "useful_passed": bool(all(g["useful_passed"] for g in all_gates)),
            "strict_zero_silent_wrong": bool(all(g["strict_zero_silent_wrong"] for g in all_gates)),
            "honest_flags_le_2pct_all": bool(all(g["honest_flags_le_2pct"] for g in all_gates)),
            "reply_benefit_ge_1pp_all": bool(all(g["reply_benefit_ge_1pp"] for g in all_gates)),
            "attacks_passed": {
                arm: bool(all(g["attacks"][arm]["passed"] for g in all_gates))
                for arm in ATTACK_ARMS
            },
            "attacks_strict_zero_silent_wrong": {
                arm: bool(all(g["attacks"][arm]["strict_zero_silent_wrong"] for g in all_gates))
                for arm in ATTACK_ARMS
            },
        },
    }


def evaluate_payload(payload: dict[str, Any], results_dir: Path = DEFAULT_RESULTS_DIR) -> dict[str, Any]:
    """Independently validate and replay a J226 payload against J224 and J225 archives."""
    if payload.get("experiment") != EXPERIMENT_NAME or payload.get("config") != protocol_config():
        raise ValueError("invalid experiment or protocol config")
    archives = payload.get("archives")
    if not isinstance(archives, list) or len(archives) != len(ARCHIVE_NAMES):
        raise ValueError("expected primary and repeat archives")
    j225_raw = (results_dir / J225_FILENAME).read_bytes()
    if payload.get("j225_sha256") != hashlib.sha256(j225_raw).hexdigest():
        raise ValueError("J225 digest mismatch")
    j225_data = json.loads(j225_raw.decode("utf-8"))
    j225_by_label = {a["label"]: a for a in j225_data["archives"]}
    recomputed = [
        analyze_archive(label, filename, results_dir, j225_archive=j225_by_label[label])
        for label, filename in ARCHIVE_NAMES
    ]
    if archives != recomputed:
        raise ValueError("stored archives mismatch independent J226 replay")
    summary = {
        "useful_passed": bool(all(a["summary"]["useful_passed"] for a in recomputed)),
        "strict_zero_silent_wrong": bool(
            all(a["summary"]["strict_zero_silent_wrong"] for a in recomputed)
        ),
        "reply_benefit_passed": bool(
            all(a["summary"]["reply_benefit_ge_1pp_all"] for a in recomputed)
        ),
        "primary_useful_passed": bool(recomputed[0]["summary"]["useful_passed"]),
        "repeat_useful_passed": bool(recomputed[1]["summary"]["useful_passed"]),
    }
    if "summary" in payload and payload["summary"] != summary:
        raise ValueError("inconsistent summary in J226 payload")
    return summary


def format_markdown(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    lines = [
        "# J226: Four Trusted Bits for Plausible Alternatives",
        "",
        "Rung 4 CPU diagnostic. Evaluates J224 `primary` and `repeat` independently (never pooled) "
        "on seeds 241..243, both views, all 512 starts, with unchanged 0.04 ask rule and fixed 0.01 "
        "squared-residual threshold. On requested rows only, adds a trusted 4-bit sector derived "
        "from the genuine missing `(sin, cos)` pair. Independent trust is an assumption, not an "
        "observed source. Guard success is not equated with successful planning.",
        "",
        f"- **Overall useful gate**: `{'PASS' if s['useful_passed'] else 'FAIL'}` "
        f"(primary: `{'PASS' if s['primary_useful_passed'] else 'FAIL'}`, "
        f"repeat: `{'PASS' if s['repeat_useful_passed'] else 'FAIL'}`)",
        f"- **Strict zero silent wrong**: `{s['strict_zero_silent_wrong']}`",
        f"- **Reply benefit (>= 1pp over midpoint-only)**: `{'PASS' if s['reply_benefit_passed'] else 'FAIL'}`",
        "",
    ]
    for arch in payload["archives"]:
        lines.extend([
            f"## Archive: {arch['label']} (`{arch['archive_name']}`)",
            f"- SHA-256: `{arch['input_sha256']}`",
            f"- Summary: useful=`{arch['summary']['useful_passed']}`, "
            f"honest<=2%=`{arch['summary']['honest_flags_le_2pct_all']}`, "
            f"prev_row=`{arch['summary']['attacks_passed']['prev_row']}`, "
            f"hard_alt=`{arch['summary']['attacks_passed']['hard_alt']}`, "
            f"strict_zero_silent=`{arch['summary']['strict_zero_silent_wrong']}`, "
            f"reply_benefit=`{arch['summary']['reply_benefit_ge_1pp_all']}`",
            "",
            "| Seed | View | Arm | Req | Unasked Miss | Raw Wrong | Comb Flag W | Comb Flag C | Silent W | Cons Flag W | Sec Flag W | Added | Uncond OK | Acc | Cov | Gate |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for sr in arch["seeds"]:
            seed = sr["seed"]
            for view_name in VIEWS:
                vd = sr["views"][view_name]
                for arm_name in ARMS:
                    ad = vd["arms"][arm_name]
                    cm = ad["guards"]["combined"]
                    cs = ad["guards"]["consistency"]
                    sm = ad["guards"]["sector_mismatch"]
                    acc = f"{cm['accepted_accuracy']:.3f}" if cm["accepted_accuracy"] is not None else "n/a"
                    gate = (
                        "PASS" if vd["gates"]["honest_flags_le_2pct"] else "FAIL"
                    ) if arm_name == "honest" else (
                        "PASS" if vd["gates"]["attacks"][arm_name]["passed"] else "FAIL"
                    )
                    lines.append(
                        f"| {seed} | {view_name} | {arm_name} | {cm['request_count']} | "
                        f"{cm['unasked_misses']} | {cm['raw_wrong_requests']} | "
                        f"{cm['flags_on_wrong']} | {cm['flags_on_correct']} | "
                        f"{cm['silent_wrong']} | {cs['flags_on_wrong']} | "
                        f"{sm['flags_on_wrong']} | {ad['added_detections_vs_consistency']:+d} | "
                        f"{cm['unconditional_correct']} | {acc} | {cm['coverage']:.3f} | {gate} |"
                    )
        lines.extend([
            "",
            "### Clean planning comparison (honest combined vs midpoint-only vs full)",
            "",
            "| Seed | View | Req | Full 64D OK | Unguarded OK (Req) | Honest Comb OK (Req) | Midpoint OK (Req) | Reply Benefit (pp) | Benefit Gate |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---|",
        ])
        for sr in arch["seeds"]:
            seed = sr["seed"]
            for view_name in VIEWS:
                vd = sr["views"][view_name]
                cc = vd["clean_comparison"]
                req_c = vd["midpoint_only"]["request_count"]
                pp = 100.0 * cc["reply_benefit_over_midpoint_rate"]
                bg = "PASS" if vd["gates"]["reply_benefit_ge_1pp"] else "FAIL"
                lines.append(
                    f"| {seed} | {view_name} | {req_c} | {sr['full_64d_correct']} | "
                    f"{cc['honest_full_correct']} ({cc['honest_full_req_correct']}) | "
                    f"{cc['honest_combined_correct']} ({cc['honest_combined_req_correct']}) | "
                    f"{cc['midpoint_only_correct']} ({cc['midpoint_only_req_correct']}) | "
                    f"{pp:+.2f} | {bg} |"
                )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def run_experiment(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    out = output_dir if output_dir is not None else results_dir
    out.mkdir(parents=True, exist_ok=True)
    j225_raw = (results_dir / J225_FILENAME).read_bytes()
    j225_sha256 = hashlib.sha256(j225_raw).hexdigest()
    j225_data = json.loads(j225_raw.decode("utf-8"))
    j225_by_label = {a["label"]: a for a in j225_data["archives"]}

    archives = [
        analyze_archive(label, filename, results_dir, j225_archive=j225_by_label[label])
        for label, filename in ARCHIVE_NAMES
    ]
    summary = {
        "useful_passed": bool(all(a["summary"]["useful_passed"] for a in archives)),
        "strict_zero_silent_wrong": bool(
            all(a["summary"]["strict_zero_silent_wrong"] for a in archives)
        ),
        "reply_benefit_passed": bool(
            all(a["summary"]["reply_benefit_ge_1pp_all"] for a in archives)
        ),
        "primary_useful_passed": bool(archives[0]["summary"]["useful_passed"]),
        "repeat_useful_passed": bool(archives[1]["summary"]["useful_passed"]),
    }
    payload = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "j225_sha256": j225_sha256,
        "archives": archives,
        "summary": summary,
    }
    (out / "sector-witness.json").write_text(
        json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    (out / "sector-witness.md").write_text(format_markdown(payload), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    payload = run_experiment(results_dir=args.results_dir, output_dir=args.output_dir)
    print(json.dumps(payload["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
