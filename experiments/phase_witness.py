"""J227: Four low bits of the original 256-bin angle.

Rung 4 CPU diagnostic on J224 saved archives (primary and repeat separately,
never pooled). Evaluates whether a trusted 4-bit phase (low bits of the
256-bin angle) derived from the genuine missing (sin, cos) goal pair catches
J225 plausible wrong replies missed by J226's coarse sectors, and compares
spending those 4 bits directly on planning via the 16 compatible bin midpoints.

Usage:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python \\
        -m experiments.phase_witness [--output-dir notes/results]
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
from experiments import sector_witness as j226

EXPERIMENT_NAME = "J227-phase-witness"
ARCHIVE_NAMES = j225.ARCHIVE_NAMES
J225_FILENAME = "coordinate-conflict.json"
J226_FILENAME = "sector-witness.json"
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

NUM_BINS = 256
NUM_PHASES = 16
TWO_PI = 2.0 * math.pi

ARMS = j225.ARMS
ATTACK_ARMS = j225.ATTACK_ARMS
GUARDS = ("combined", "consistency", "phase_mismatch", "j226_combined", "none")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = ROOT / "notes" / "results"


def protocol_config() -> dict[str, Any]:
    return {
        "archives": [name for _, name in ARCHIVE_NAMES],
        "j225_archive": J225_FILENAME,
        "j226_archive": J226_FILENAME,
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
        "num_bins": NUM_BINS,
        "num_phases": NUM_PHASES,
        "max_honest_flag_rate": MAX_HONEST_FLAG_RATE,
        "min_attack_raw_wrong": MIN_ATTACK_RAW_WRONG,
        "min_attack_flag_rate": MIN_ATTACK_FLAG_RATE,
        "min_reply_benefit_rate": MIN_REPLY_BENEFIT_RATE,
    }


def pair_to_phase(pair: np.ndarray) -> int:
    """Map a (sin, cos) pair to a 4-bit low phase in {0, ..., 15}.

    Formula: floor(256 * (atan2(sin, cos) mod 2pi) / (2pi)) mod 16.
    """
    arr = np.asarray(pair, dtype=np.float64)
    if arr.shape != (2,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"invalid (sin, cos) pair: {arr!r}")
    angle = math.atan2(float(arr[0]), float(arr[1])) % TWO_PI
    return int(math.floor(NUM_BINS * angle / TWO_PI)) % NUM_PHASES


def phase_midpoint_pairs(phase: int) -> np.ndarray:
    """Return the 16 compatible unit (sin, cos) bin midpoints for phase in {0, ..., 15}."""
    if type(phase) is not int or phase < 0 or phase >= NUM_PHASES:
        raise ValueError(f"invalid phase integer: {phase!r}")
    ks = np.arange(NUM_BINS // NUM_PHASES, dtype=np.float64)
    angles = (phase + NUM_PHASES * ks + 0.5) * TWO_PI / NUM_BINS
    return np.stack((np.sin(angles), np.cos(angles)), axis=1)


def run_phase_guarded_policy(
    pred_vis_pairs: np.ndarray,
    pred_comp_pairs: np.ndarray,
    obs_vis_pairs: np.ndarray,
    fetch_goal_pair: Callable[[int], np.ndarray],
    fetch_trusted_phase: Callable[[int], int],
    guard: str = "combined",
    ask_threshold: float = ASK_THRESHOLD,
    residual_tol_sq: float = GUARD_RESIDUAL_TOL_SQ,
) -> dict[str, Any]:
    """Pure single-case policy with raw complementary reply and trusted 4-bit phase.

    On unasked rows neither callback is invoked. On asked rows the policy fetches
    one (possibly corrupt) raw pair and one trusted integer phase in [0, 15].
    Raw plan choice is never altered by the guard; flags mean abstain.
    """
    if guard not in ("combined", "consistency", "phase_mismatch", "none"):
        raise ValueError(f"unknown policy guard: {guard!r}")
    pv = np.asarray(pred_vis_pairs, dtype=np.float64)
    pc = np.asarray(pred_comp_pairs, dtype=np.float64)
    gv = np.asarray(obs_vis_pairs, dtype=np.float64)
    if pv.ndim != 3 or pv.shape[2] != 2 or pc.shape != pv.shape or gv.shape != (pv.shape[0], 2):
        raise ValueError(
            f"shape mismatch: pred_vis={pv.shape}, pred_comp={pc.shape}, obs_vis={gv.shape}"
        )
    if not (np.all(np.isfinite(pv)) and np.all(np.isfinite(pc)) and np.all(np.isfinite(gv))):
        raise ValueError("nonfinite inputs to run_phase_guarded_policy")

    n = pv.shape[0]
    choices = np.empty(n, dtype=np.int32)
    ask_mask = np.zeros(n, dtype=bool)
    flags = np.zeros(n, dtype=bool)
    flag_consistency = np.zeros(n, dtype=bool)
    flag_phase = np.zeros(n, dtype=bool)
    trusted_phases = np.full(n, -1, dtype=np.int32)
    reply_phases = np.full(n, -1, dtype=np.int32)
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
            t_phase = fetch_trusted_phase(i)
            if type(t_phase) is not int or t_phase < 0 or t_phase >= NUM_PHASES:
                raise ValueError(f"row {i}: invalid trusted phase {t_phase!r}")
            r_phase = pair_to_phase(comp_goal_pair)
            trusted_phases[i] = t_phase
            reply_phases[i] = r_phase

            comp_sq_row = j224._pair_sq_dists(pc[i], comp_goal_pair)
            sum_sq_row = vis_sq_row + comp_sq_row
            chosen = int(np.argmin(sum_sq_row))
            choices[i] = chosen
            ms = float(sum_sq_row[chosen])
            min_sum_res[i] = ms

            fc = bool(ms > residual_tol_sq)
            fp = bool(r_phase != t_phase)
            flag_consistency[i] = fc
            flag_phase[i] = fp
            if guard == "combined":
                flags[i] = fc or fp
            elif guard == "consistency":
                flags[i] = fc
            elif guard == "phase_mismatch":
                flags[i] = fp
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
        "flag_phase": flag_phase,
        "trusted_phases": trusted_phases,
        "reply_phases": reply_phases,
        "min_sum_res": min_sum_res,
        "reads": reads,
    }


def run_phase_only_policy(
    pred_vis_pairs: np.ndarray,
    pred_comp_pairs: np.ndarray,
    obs_vis_pairs: np.ndarray,
    fetch_trusted_phase: Callable[[int], int],
    ask_threshold: float = ASK_THRESHOLD,
) -> dict[str, Any]:
    """Plan using only the trusted 4-bit phase (16 compatible bin midpoints); no abstention."""
    pv = np.asarray(pred_vis_pairs, dtype=np.float64)
    pc = np.asarray(pred_comp_pairs, dtype=np.float64)
    gv = np.asarray(obs_vis_pairs, dtype=np.float64)
    if pv.ndim != 3 or pv.shape[2] != 2 or pc.shape != pv.shape or gv.shape != (pv.shape[0], 2):
        raise ValueError(
            f"shape mismatch: pred_vis={pv.shape}, pred_comp={pc.shape}, obs_vis={gv.shape}"
        )
    if not (np.all(np.isfinite(pv)) and np.all(np.isfinite(pc)) and np.all(np.isfinite(gv))):
        raise ValueError("nonfinite inputs to run_phase_only_policy")

    n = pv.shape[0]
    choices = np.empty(n, dtype=np.int32)
    ask_mask = np.zeros(n, dtype=bool)
    trusted_phases = np.full(n, -1, dtype=np.int32)
    reads: list[int] = []

    for i in range(n):
        vis_sq_row = j224._pair_sq_dists(pv[i], gv[i])
        partial_choice, should_ask, _ = j223.decide_single_case(
            vis_sq_row, threshold=ask_threshold
        )
        if should_ask:
            ask_mask[i] = True
            reads.append(i)
            t_phase = fetch_trusted_phase(i)
            midpoints = phase_midpoint_pairs(t_phase)  # (16, 2)
            trusted_phases[i] = t_phase
            # pc[i] has shape (P, 2); diff shape (P, 16, 2)
            diff = pc[i][:, None, :] - midpoints[None, :, :]
            comp_sq_row = np.min(np.sum(diff * diff, axis=2), axis=1)
            sum_sq_row = vis_sq_row + comp_sq_row
            choices[i] = int(np.argmin(sum_sq_row))
        else:
            choices[i] = partial_choice

    return {
        "choices": choices,
        "ask_mask": ask_mask,
        "trusted_phases": trusted_phases,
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
    return j226._score_arm_guard(raw_choices, ask_mask, flags, true_sq, tol_sq=tol_sq)


def evaluate_view_witness(
    pred_vis_pairs: np.ndarray,
    pred_comp_pairs: np.ndarray,
    obs_vis_pairs: np.ndarray,
    obs_comp_pairs: np.ndarray,
    sim_vis_pairs: np.ndarray,
    sim_comp_pairs: np.ndarray,
    true_sq: np.ndarray,
    j225_view: dict[str, Any] | None = None,
    j226_view: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run all J225 arms, phase guards, J226 comparison, and phase-only control on one cell."""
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
    true_phases = [pair_to_phase(gc[i]) for i in range(n)]
    true_sectors = [j226.pair_to_sector(gc[i]) for i in range(n)]

    # Phase-only control (no abstention, uses only trusted 4-bit phase)
    po_rc: dict[int, int] = {}

    def _fetch_po_phase(idx: int) -> int:
        if type(idx) is not int or idx < 0 or idx >= n:
            raise ValueError(f"invalid phase index: {idx!r}")
        po_rc[idx] = po_rc.get(idx, 0) + 1
        if po_rc[idx] > 1:
            raise ValueError(f"duplicate phase read for row {idx}")
        return true_phases[idx]

    po_res = run_phase_only_policy(pv, pc, gv, _fetch_po_phase, ask_threshold=ASK_THRESHOLD)
    po_requested = np.flatnonzero(po_res["ask_mask"]).tolist()
    if list(po_rc.keys()) != po_res["reads"] or set(po_res["reads"]) != set(po_requested):
        raise ValueError("phase_only: read log mismatch")
    po_ok = truth[rows, po_res["choices"]] <= TOL_SQ
    po_req_ok = int(np.sum(po_res["ask_mask"] & po_ok))
    po_total_ok = int(np.sum(po_ok))
    po_req_count = int(np.sum(po_res["ask_mask"]))

    arms_out: dict[str, Any] = {}
    honest_choices: np.ndarray | None = None
    honest_ask_mask: np.ndarray | None = None

    for arm_name in ARMS:
        replies = arm_replies[arm_name]
        guard_runs: dict[str, dict[str, Any]] = {}
        for guard_name in ("combined", "consistency", "phase_mismatch", "none"):
            pair_rc: dict[int, int] = {}
            ph_rc: dict[int, int] = {}

            def _fetch_pair(idx: int, _replies: np.ndarray = replies, _rc: dict[int, int] = pair_rc) -> np.ndarray:
                if type(idx) is not int or idx < 0 or idx >= n:
                    raise ValueError(f"invalid pair index: {idx!r}")
                _rc[idx] = _rc.get(idx, 0) + 1
                if _rc[idx] > 1:
                    raise ValueError(f"duplicate pair read for row {idx}")
                return _replies[idx].copy()

            def _fetch_phase(idx: int, _rc: dict[int, int] = ph_rc) -> int:
                if type(idx) is not int or idx < 0 or idx >= n:
                    raise ValueError(f"invalid phase index: {idx!r}")
                _rc[idx] = _rc.get(idx, 0) + 1
                if _rc[idx] > 1:
                    raise ValueError(f"duplicate phase read for row {idx}")
                return true_phases[idx]

            res = run_phase_guarded_policy(
                pv, pc, gv, _fetch_pair, _fetch_phase,
                guard=guard_name, ask_threshold=ASK_THRESHOLD,
                residual_tol_sq=GUARD_RESIDUAL_TOL_SQ,
            )
            requested = np.flatnonzero(res["ask_mask"]).tolist()
            if list(pair_rc.keys()) != res["reads"] or set(res["reads"]) != set(requested):
                raise ValueError(f"{arm_name}/{guard_name}: pair read log mismatch")
            if list(ph_rc.keys()) != res["reads"] or set(ph_rc.keys()) != set(requested):
                raise ValueError(f"{arm_name}/{guard_name}: phase read log mismatch")
            guard_runs[guard_name] = res

        base = guard_runs["combined"]
        if arm_name == "honest":
            honest_choices = base["choices"]
            honest_ask_mask = base["ask_mask"]
            if not np.array_equal(po_res["ask_mask"], honest_ask_mask):
                raise ValueError("phase_only ask_mask diverged from honest")
            unasked = ~honest_ask_mask
            if not np.array_equal(po_res["choices"][unasked], honest_choices[unasked]):
                raise ValueError("phase_only unasked choices diverged from honest")
        else:
            assert honest_ask_mask is not None and honest_choices is not None
            if not np.array_equal(base["ask_mask"], honest_ask_mask):
                raise ValueError(f"{arm_name}: ask_mask diverged from honest")
            unasked = ~honest_ask_mask
            if not np.array_equal(base["choices"][unasked], honest_choices[unasked]):
                raise ValueError(f"{arm_name}: unasked choices diverged from honest")

        # Compute J226 coarse combined flags independently
        j226_flag_comb = np.zeros(n, dtype=bool)
        for idx in base["reads"]:
            r_sec = j226.pair_to_sector(replies[idx])
            j226_flag_comb[idx] = bool(base["flag_consistency"][idx]) or (r_sec != true_sectors[idx])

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

        # Verify coarse combined guard against saved J226
        if j226_view is not None:
            saved_226_rows = j226_view["arms"][arm_name]["requested_rows"]
            if [r["row"] for r in saved_226_rows] != base["reads"]:
                raise ValueError(f"{arm_name}: reads mismatch saved J226")
            for sr in saved_226_rows:
                idx = int(sr["row"])
                if bool(sr["flag_combined"]) != bool(j226_flag_comb[idx]):
                    raise ValueError(f"{arm_name}: J226 flag_combined mismatch at row {idx}")

        guards_metrics = {
            g: _score_arm_guard(
                guard_runs[g]["choices"], base["ask_mask"], guard_runs[g]["flags"], truth
            )
            for g in ("combined", "consistency", "phase_mismatch", "none")
        }
        guards_metrics["j226_combined"] = _score_arm_guard(
            base["choices"], base["ask_mask"], j226_flag_comb, truth
        )

        raw_wrong_req = base["ask_mask"] & (truth[rows, base["choices"]] > TOL_SQ)
        added_vs_cons = int(np.sum(raw_wrong_req & base["flag_phase"] & ~base["flag_consistency"]))
        added_vs_j226 = int(np.sum(raw_wrong_req & base["flags"] & ~j226_flag_comb))
        lost_vs_j226 = int(np.sum(raw_wrong_req & j226_flag_comb & ~base["flags"]))

        req_rows = []
        for idx in base["reads"]:
            c = int(base["choices"][idx])
            req_rows.append({
                "row": int(idx),
                "choice": c,
                "ok": bool(truth[idx, c] <= TOL_SQ),
                "trusted_phase": int(base["trusted_phases"][idx]),
                "reply_phase": int(base["reply_phases"][idx]),
                "flag_consistency": bool(base["flag_consistency"][idx]),
                "flag_phase": bool(base["flag_phase"][idx]),
                "flag_combined": bool(base["flags"][idx]),
                "flag_j226_combined": bool(j226_flag_comb[idx]),
            })

        arms_out[arm_name] = {
            "guards": guards_metrics,
            "added_detections_vs_consistency": added_vs_cons,
            "added_detections_vs_j226": added_vs_j226,
            "lost_detections_vs_j226": lost_vs_j226,
            "requested_rows": req_rows,
        }

    # Honest clean successes vs phase-only and full
    honest_comb = arms_out["honest"]["guards"]["combined"]
    honest_full = arms_out["honest"]["guards"]["none"]
    po_clean_metrics = {
        "request_count": po_req_count,
        "unconditional_correct": po_total_ok,
        "unconditional_correct_rate": float(po_total_ok / n),
        "req_unconditional_correct": po_req_ok,
        "req_unconditional_correct_rate": float(po_req_ok / po_req_count) if po_req_count > 0 else None,
        "unasked_misses": int(np.sum(~po_res["ask_mask"] & ~po_ok)),
    }
    reply_benefit_diff = (
        (honest_comb["req_unconditional_correct"] - po_req_ok) / po_req_count
        if po_req_count > 0 else 0.0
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
        "phase_only": po_clean_metrics,
        "clean_comparison": {
            "honest_combined_correct": honest_comb["unconditional_correct"],
            "honest_full_correct": honest_full["unconditional_correct"],
            "phase_only_correct": po_total_ok,
            "honest_combined_req_correct": honest_comb["req_unconditional_correct"],
            "honest_full_req_correct": honest_full["req_unconditional_correct"],
            "phase_only_req_correct": po_req_ok,
            "reply_benefit_over_phase_only_rate": float(reply_benefit_diff),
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
    j226_archive: dict[str, Any] | None = None,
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
    j226_by_seed = (
        {int(s["seed"]): s["views"] for s in j226_archive["seeds"]}
        if j226_archive is not None else {}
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
            j226_view = j226_by_seed[seed][view_name] if seed in j226_by_seed else None
            views_out[view_name] = evaluate_view_witness(
                pv, pc, gv, gc, sv, sc, true_sq,
                j225_view=j225_view, j226_view=j226_view,
            )
        full = np.asarray(rec["full"]["choices"])
        full_ok = int(np.sum(true_sq[np.arange(len(full)), full] <= TOL_SQ))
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
    """Independently validate and replay a J227 payload against J224, J225, and J226 archives."""
    if payload.get("experiment") != EXPERIMENT_NAME or payload.get("config") != protocol_config():
        raise ValueError("invalid experiment or protocol config")
    archives = payload.get("archives")
    if not isinstance(archives, list) or len(archives) != len(ARCHIVE_NAMES):
        raise ValueError("expected primary and repeat archives")
    j225_raw = (results_dir / J225_FILENAME).read_bytes()
    if payload.get("j225_sha256") != hashlib.sha256(j225_raw).hexdigest():
        raise ValueError("J225 digest mismatch")
    j226_raw = (results_dir / J226_FILENAME).read_bytes()
    if payload.get("j226_sha256") != hashlib.sha256(j226_raw).hexdigest():
        raise ValueError("J226 digest mismatch")
    j225_data = json.loads(j225_raw.decode("utf-8"))
    j225_by_label = {a["label"]: a for a in j225_data["archives"]}
    j226_data = json.loads(j226_raw.decode("utf-8"))
    j226_by_label = {a["label"]: a for a in j226_data["archives"]}

    recomputed = [
        analyze_archive(
            label, filename, results_dir,
            j225_archive=j225_by_label[label],
            j226_archive=j226_by_label[label],
        )
        for label, filename in ARCHIVE_NAMES
    ]
    if archives != recomputed:
        raise ValueError("stored archives mismatch independent J227 replay")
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
        raise ValueError("inconsistent summary in J227 payload")
    return summary


def format_markdown(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    lines = [
        "# J227: Four Low Bits of the Original 256-Bin Angle",
        "",
        "Rung 4 CPU diagnostic. Evaluates J224 `primary` and `repeat` independently (never pooled) "
        "on seeds 241..243, both views, all 512 starts, with unchanged 0.04 ask rule and fixed 0.01 "
        "squared-residual threshold. On requested rows only, adds a trusted 4-bit phase derived "
        "from the genuine missing `(sin, cos)` pair (`floor(256 * (atan2(sin, cos) mod 2pi) / (2pi)) mod 16`). "
        "Independent trust is an assumption, not an observed source. Guard success is not equated "
        "with successful planning.",
        "",
        f"- **Overall useful gate**: `{'PASS' if s['useful_passed'] else 'FAIL'}` "
        f"(primary: `{'PASS' if s['primary_useful_passed'] else 'FAIL'}`, "
        f"repeat: `{'PASS' if s['repeat_useful_passed'] else 'FAIL'}`)",
        f"- **Strict zero silent wrong**: `{s['strict_zero_silent_wrong']}`",
        f"- **Reply benefit (>= 1pp over phase-only)**: `{'PASS' if s['reply_benefit_passed'] else 'FAIL'}`",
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
            "| Seed | View | Arm | Req | Unasked Miss | Raw Wrong | Comb Flag W | Comb Flag C | Silent W | Cons Flag W | Phase Flag W | J226 Flag W | +Cons | +J226 | -J226 | Uncond OK | Acc | Cov | Gate |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for sr in arch["seeds"]:
            seed = sr["seed"]
            for view_name in VIEWS:
                vd = sr["views"][view_name]
                for arm_name in ARMS:
                    ad = vd["arms"][arm_name]
                    cm = ad["guards"]["combined"]
                    cs = ad["guards"]["consistency"]
                    pm = ad["guards"]["phase_mismatch"]
                    jm = ad["guards"]["j226_combined"]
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
                        f"{pm['flags_on_wrong']} | {jm['flags_on_wrong']} | "
                        f"{ad['added_detections_vs_consistency']:+d} | "
                        f"{ad['added_detections_vs_j226']:+d} | "
                        f"{ad['lost_detections_vs_j226']:d} | "
                        f"{cm['unconditional_correct']} | {acc} | {cm['coverage']:.3f} | {gate} |"
                    )
        lines.extend([
            "",
            "### Clean planning comparison (honest combined vs phase-only vs full 64D)",
            "",
            "| Seed | View | Req | Full 64D OK | Unguarded OK (Req) | Honest Comb OK (Req) | Phase-Only OK (Req) | Reply Benefit (pp) | Benefit Gate |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---|",
        ])
        for sr in arch["seeds"]:
            seed = sr["seed"]
            for view_name in VIEWS:
                vd = sr["views"][view_name]
                cc = vd["clean_comparison"]
                req_c = vd["phase_only"]["request_count"]
                pp = 100.0 * cc["reply_benefit_over_phase_only_rate"]
                bg = "PASS" if vd["gates"]["reply_benefit_ge_1pp"] else "FAIL"
                lines.append(
                    f"| {seed} | {view_name} | {req_c} | {sr['full_64d_correct']} | "
                    f"{cc['honest_full_correct']} ({cc['honest_full_req_correct']}) | "
                    f"{cc['honest_combined_correct']} ({cc['honest_combined_req_correct']}) | "
                    f"{cc['phase_only_correct']} ({cc['phase_only_req_correct']}) | "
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

    j226_raw = (results_dir / J226_FILENAME).read_bytes()
    j226_sha256 = hashlib.sha256(j226_raw).hexdigest()
    j226_data = json.loads(j226_raw.decode("utf-8"))
    j226_by_label = {a["label"]: a for a in j226_data["archives"]}

    archives = [
        analyze_archive(
            label, filename, results_dir,
            j225_archive=j225_by_label[label],
            j226_archive=j226_by_label[label],
        )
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
        "j226_sha256": j226_sha256,
        "archives": archives,
        "summary": summary,
    }
    (out / "phase-witness.json").write_text(
        json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    (out / "phase-witness.md").write_text(format_markdown(payload), encoding="utf-8")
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
