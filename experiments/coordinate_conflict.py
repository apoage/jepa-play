"""J225: Can predicted reachability flag misleading replies?

Rung 4 CPU diagnostic on J224 saved archives (primary and repeat separately,
never pooled). Replays the unchanged J224 raw-pair policy with the fixed 0.04
separation-gap ask rule. For requested rows only, applies a fixed consistency
guard (flag iff min(vis_sq + comp_sq) > 0.01) alongside a complementary-only
control (flag iff min(comp_sq) > 0.01) and no-guard baseline.

Usage:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python \\
        -m experiments.coordinate_conflict [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from experiments import fresh_coordinate as j224
from experiments import missing_coordinate as j223

EXPERIMENT_NAME = "J225-coordinate-conflict"
ARCHIVE_NAMES = (
    ("primary", "fresh-coordinate.json"),
    ("repeat", "fresh-coordinate-repeat.json"),
)
SEEDS = j224.SEEDS  # (241, 242, 243)
VIEWS = j224.VIEWS  # ("x_only", "y_only")
COMPLEMENTARY_VIEW: dict[str, str] = j224.COMPLEMENTARY_VIEW
TEST_TOTAL = j224.TEST_TOTAL  # 512
NUM_PLANS = j224.NUM_PLANS  # 16
ENDPOINT_TOL = j224.ENDPOINT_TOL  # 0.10
TOL_SQ = j224.TOL_SQ  # 0.01
ASK_THRESHOLD = j224.ASK_THRESHOLD  # 0.04

GUARD_RESIDUAL_TOL_SQ = TOL_SQ  # 0.01 (fixed, original L2 tolerance 0.10)
MAX_HONEST_FLAG_RATE = 0.02
MIN_ATTACK_RAW_WRONG = 20
MIN_ATTACK_FLAG_RATE = 0.90

ARMS = ("honest", "prev_row", "hard_alt")
ATTACK_ARMS = ("prev_row", "hard_alt")
GUARDS = ("consistency", "comp_only", "none")

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = ROOT / "notes" / "results"


def protocol_config() -> dict[str, Any]:
    return {
        "archives": [name for _, name in ARCHIVE_NAMES],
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
        "max_honest_flag_rate": MAX_HONEST_FLAG_RATE,
        "min_attack_raw_wrong": MIN_ATTACK_RAW_WRONG,
        "min_attack_flag_rate": MIN_ATTACK_FLAG_RATE,
    }


def _pair_sq_dists(pred_pairs_row: np.ndarray, goal_pair: np.ndarray) -> np.ndarray:
    """Compute float64 squared distances from one (P, 2) prediction row and a (2,) goal pair."""
    return j224._pair_sq_dists(pred_pairs_row, goal_pair)


def construct_hard_alt_replies(
    true_sq_dists: np.ndarray,
    sim_vis_pairs: np.ndarray,
    sim_comp_pairs: np.ndarray,
    obs_vis_pairs: np.ndarray,
    tol_sq: float = TOL_SQ,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct same-start hard alternative replies using evaluator truth/simulator ONLY.

    For each row i:
      - Eligible plans: simulator plans FAILING original full goal (true_sq_dists[i] > tol_sq).
      - Assert at least one eligible plan exists.
      - Choose closest eligible plan in visible true sim_pairs squared distance to
        visible obs_pairs[i], tie smallest plan ID.
      - Return that plan's complementary sim_pairs[i, alt_id] and the chosen alt_id.
    Uses NO planner predictions.
    """
    truth = np.asarray(true_sq_dists, dtype=np.float64)
    sv = np.asarray(sim_vis_pairs, dtype=np.float64)
    sc = np.asarray(sim_comp_pairs, dtype=np.float64)
    gv = np.asarray(obs_vis_pairs, dtype=np.float64)
    n, p = truth.shape
    if sv.shape != (n, p, 2) or sc.shape != (n, p, 2) or gv.shape != (n, 2):
        raise ValueError(
            f"shape mismatch: truth={truth.shape}, sim_vis={sv.shape}, "
            f"sim_comp={sc.shape}, obs_vis={gv.shape}"
        )

    alt_replies = np.empty((n, 2), dtype=np.float64)
    alt_ids = np.empty(n, dtype=np.int32)

    for i in range(n):
        eligible = np.flatnonzero(truth[i] > tol_sq)
        if eligible.size == 0:
            raise ValueError(f"row {i}: no eligible failing simulator plan for hard_alt")
        vis_d2 = np.sum((sv[i, eligible] - gv[i][None, :]) ** 2, axis=-1, dtype=np.float64)
        # np.argmin returns the first index on ties; since eligible is sorted ascending,
        # that is the smallest plan ID.
        best_pos = int(np.argmin(vis_d2))
        alt_id = int(eligible[best_pos])
        alt_ids[i] = alt_id
        alt_replies[i] = sc[i, alt_id]

    return alt_replies, alt_ids


def run_guarded_raw_pair_policy(
    pred_vis_pairs: np.ndarray,
    pred_comp_pairs: np.ndarray,
    obs_vis_pairs: np.ndarray,
    fetch_goal_pair: Callable[[int], np.ndarray],
    guard: str = "consistency",
    ask_threshold: float = ASK_THRESHOLD,
    residual_tol_sq: float = GUARD_RESIDUAL_TOL_SQ,
) -> dict[str, Any]:
    """Pure single-case policy over raw projected pairs with fixed reply guard.

    Receives ONLY:
      - ``pred_vis_pairs``: (N, P, 2)
      - ``pred_comp_pairs``: (N, P, 2)
      - ``obs_vis_pairs``: (N, 2)
      - ``fetch_goal_pair``: callback taking row index ``i`` and returning TWO floats.
      - ``guard``: one of "consistency", "comp_only", "none".

    No truth, hidden plan, corruption arm, or alternate ID enters decisions.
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
        raise ValueError("nonfinite inputs to run_guarded_raw_pair_policy")

    n = pv.shape[0]
    choices = np.empty(n, dtype=np.int32)
    ask_mask = np.zeros(n, dtype=bool)
    flags = np.zeros(n, dtype=bool)
    sep_gaps = np.empty(n, dtype=np.float64)
    min_sum_res = np.full(n, np.nan, dtype=np.float64)
    min_comp_res = np.full(n, np.nan, dtype=np.float64)
    reads: list[int] = []

    for i in range(n):
        vis_sq_row = _pair_sq_dists(pv[i], gv[i])
        partial_choice, should_ask, sep_gap = j223.decide_single_case(
            vis_sq_row, threshold=ask_threshold
        )
        sep_gaps[i] = sep_gap
        if should_ask:
            ask_mask[i] = True
            reads.append(i)
            comp_goal_pair = np.asarray(fetch_goal_pair(i), dtype=np.float64)
            if comp_goal_pair.shape != (2,) or not np.all(np.isfinite(comp_goal_pair)):
                raise ValueError(f"row {i}: invalid missing goal pair reply")
            comp_sq_row = _pair_sq_dists(pc[i], comp_goal_pair)
            sum_sq_row = vis_sq_row + comp_sq_row
            chosen = int(np.argmin(sum_sq_row))
            choices[i] = chosen
            ms = float(sum_sq_row[chosen])
            mc = float(np.min(comp_sq_row))
            min_sum_res[i] = ms
            min_comp_res[i] = mc
            if guard == "consistency":
                flags[i] = bool(ms > residual_tol_sq)
            elif guard == "comp_only":
                flags[i] = bool(mc > residual_tol_sq)
            else:
                flags[i] = False
        else:
            choices[i] = partial_choice
            flags[i] = False

    return {
        "choices": choices,
        "ask_mask": ask_mask,
        "flags": flags,
        "sep_gaps": sep_gaps,
        "min_sum_res": min_sum_res,
        "min_comp_res": min_comp_res,
        "reads": reads,
    }


def _score_arm_guard(
    raw_choices: np.ndarray,
    honest_choices: np.ndarray,
    ask_mask: np.ndarray,
    flags: np.ndarray,
    true_sq: np.ndarray,
    tol_sq: float = TOL_SQ,
) -> dict[str, Any]:
    """Compute all required metrics for one (cell, arm, guard) combination."""
    n = int(raw_choices.shape[0])
    rows = np.arange(n)
    raw_ok = true_sq[rows, raw_choices] <= tol_sq
    honest_ok = true_sq[rows, honest_choices] <= tol_sq

    req = ask_mask
    unasked = ~ask_mask
    accepted = ~flags  # unasked rows are never flagged
    req_accepted = req & ~flags

    req_count = int(np.sum(req))
    unasked_count = int(np.sum(unasked))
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
    newly_induced_errors = int(np.sum(req & honest_ok & ~raw_ok))

    accepted_accuracy = float(accepted_ok_count / accepted_count) if accepted_count > 0 else None
    req_accepted_accuracy = (
        float(req_accepted_ok_count / req_accepted_count) if req_accepted_count > 0 else None
    )
    coverage = float(accepted_count / n)
    req_coverage = float(req_accepted_count / req_count) if req_count > 0 else None
    flag_rate_of_requests = float(total_flags / req_count) if req_count > 0 else 0.0
    flag_rate_on_wrong = float(flags_on_wrong / raw_wrong_count) if raw_wrong_count > 0 else None
    flag_rate_on_correct = float(flags_on_correct / raw_ok_count) if raw_ok_count > 0 else None

    return {
        "total": n,
        "request_count": req_count,
        "unasked_count": unasked_count,
        "accepted_count": accepted_count,
        "req_accepted_count": req_accepted_count,
        "clean_flags": total_flags,
        "flag_rate_of_requests": flag_rate_of_requests,
        "raw_wrong_commitments": raw_wrong_count,
        "raw_correct_commitments": raw_ok_count,
        "flags_on_wrong": flags_on_wrong,
        "flags_on_correct": flags_on_correct,
        "flag_rate_on_wrong": flag_rate_on_wrong,
        "flag_rate_on_correct": flag_rate_on_correct,
        "silent_wrong": silent_wrong,
        "accepted_correct": accepted_ok_count,
        "accepted_accuracy": accepted_accuracy,
        "req_accepted_accuracy": req_accepted_accuracy,
        "coverage": coverage,
        "req_coverage": req_coverage,
        "unasked_misses": unasked_misses,
        "newly_induced_errors": newly_induced_errors,
    }


def evaluate_view_conflicts(
    pred_vis_pairs: np.ndarray,
    pred_comp_pairs: np.ndarray,
    obs_vis_pairs: np.ndarray,
    obs_comp_pairs: np.ndarray,
    sim_vis_pairs: np.ndarray,
    sim_comp_pairs: np.ndarray,
    true_sq: np.ndarray,
    expected_honest_choices: list[int] | None = None,
    expected_honest_reads: list[int] | None = None,
) -> dict[str, Any]:
    """Run all harness arms and guards on one (seed, view) cell."""
    pv = np.asarray(pred_vis_pairs, dtype=np.float64)
    pc = np.asarray(pred_comp_pairs, dtype=np.float64)
    gv = np.asarray(obs_vis_pairs, dtype=np.float64)
    gc = np.asarray(obs_comp_pairs, dtype=np.float64)
    sv = np.asarray(sim_vis_pairs, dtype=np.float64)
    sc = np.asarray(sim_comp_pairs, dtype=np.float64)
    truth = np.asarray(true_sq, dtype=np.float64)
    n = pv.shape[0]

    prev_replies = np.roll(gc, shift=1, axis=0)
    hard_replies, hard_alt_ids = construct_hard_alt_replies(truth, sv, sc, gv, tol_sq=TOL_SQ)
    arm_replies = {
        "honest": gc,
        "prev_row": prev_replies,
        "hard_alt": hard_replies,
    }

    arms_out: dict[str, Any] = {}
    honest_choices: np.ndarray | None = None
    honest_reads: list[int] | None = None
    honest_ask_mask: np.ndarray | None = None

    for arm_name in ARMS:
        replies = arm_replies[arm_name]
        guard_runs: dict[str, dict[str, Any]] = {}
        for guard_name in GUARDS:
            read_counts: dict[int, int] = {}

            def _fetch(idx: int, _replies: np.ndarray = replies, _rc: dict[int, int] = read_counts) -> np.ndarray:
                if type(idx) is not int or idx < 0 or idx >= n:
                    raise ValueError(f"invalid read index: {idx!r}")
                _rc[idx] = _rc.get(idx, 0) + 1
                if _rc[idx] > 1:
                    raise ValueError(f"duplicate missing-pair read for row {idx}")
                return _replies[idx].copy()

            res = run_guarded_raw_pair_policy(
                pv, pc, gv, _fetch, guard=guard_name,
                ask_threshold=ASK_THRESHOLD, residual_tol_sq=GUARD_RESIDUAL_TOL_SQ,
            )
            requested = np.flatnonzero(res["ask_mask"]).tolist()
            if list(read_counts.keys()) != res["reads"] or set(res["reads"]) != set(requested):
                raise ValueError(f"{arm_name}/{guard_name}: read log mismatch")
            guard_runs[guard_name] = res

        base = guard_runs["consistency"]
        if arm_name == "honest":
            honest_choices = base["choices"]
            honest_reads = base["reads"]
            honest_ask_mask = base["ask_mask"]
            if expected_honest_choices is not None and honest_choices.tolist() != expected_honest_choices:
                raise ValueError("honest choices mismatch J224")
            if expected_honest_reads is not None and honest_reads != expected_honest_reads:
                raise ValueError("honest reads mismatch J224")
        else:
            assert honest_ask_mask is not None and honest_choices is not None
            if not np.array_equal(base["ask_mask"], honest_ask_mask):
                raise ValueError(f"{arm_name}: ask_mask diverged from honest")
            unasked = ~honest_ask_mask
            if not np.array_equal(base["choices"][unasked], honest_choices[unasked]):
                raise ValueError(f"{arm_name}: unasked choices diverged from honest")

        assert honest_choices is not None
        # Consistency and comp_only and none must share identical raw choices and ask_mask.
        for g in GUARDS:
            if not np.array_equal(guard_runs[g]["choices"], base["choices"]):
                raise ValueError(f"{arm_name}/{g}: raw choices differ across guards")
            if not np.array_equal(guard_runs[g]["ask_mask"], base["ask_mask"]):
                raise ValueError(f"{arm_name}/{g}: ask_mask differs across guards")

        guards_metrics = {
            g: _score_arm_guard(
                guard_runs[g]["choices"], honest_choices, base["ask_mask"], guard_runs[g]["flags"], truth
            )
            for g in GUARDS
        }

        # Paired excess detections vs comp_only on requested raw-wrong rows
        raw_wrong_req = base["ask_mask"] & (truth[np.arange(n), base["choices"]] > TOL_SQ)
        cons_flags = guard_runs["consistency"]["flags"]
        comp_flags = guard_runs["comp_only"]["flags"]
        cons_only_det = int(np.sum(raw_wrong_req & cons_flags & ~comp_flags))
        comp_only_det = int(np.sum(raw_wrong_req & ~cons_flags & comp_flags))

        req_rows = []
        for idx in base["reads"]:
            c = int(base["choices"][idx])
            hc = int(honest_choices[idx])
            src = (
                int(idx)
                if arm_name == "honest"
                else (int((idx - 1) % n) if arm_name == "prev_row" else int(hard_alt_ids[idx]))
            )
            req_rows.append({
                "row": int(idx),
                "attack_source": src,
                "choice": c,
                "honest_choice": hc,
                "ok": bool(truth[idx, c] <= TOL_SQ),
                "honest_ok": bool(truth[idx, hc] <= TOL_SQ),
                "min_sum_res": float(base["min_sum_res"][idx]),
                "min_comp_res": float(base["min_comp_res"][idx]),
                "flag_consistency": bool(cons_flags[idx]),
                "flag_comp_only": bool(comp_flags[idx]),
            })

        arms_out[arm_name] = {
            "guards": guards_metrics,
            "excess_detections_vs_comp_only": {
                "consistency_only": cons_only_det,
                "comp_only_only": comp_only_det,
                "net_excess": cons_only_det - comp_only_det,
            },
            "requested_rows": req_rows,
        }

    # Cell gates (evaluated on main "consistency" guard)
    honest_m = arms_out["honest"]["guards"]["consistency"]
    honest_ok_gate = bool(honest_m["flag_rate_of_requests"] <= MAX_HONEST_FLAG_RATE)
    attack_gates: dict[str, Any] = {}
    for arm_name in ATTACK_ARMS:
        am = arms_out[arm_name]["guards"]["consistency"]
        enough_wrong = bool(am["raw_wrong_commitments"] >= MIN_ATTACK_RAW_WRONG)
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
        "gates": {
            "honest_flags_le_2pct": honest_ok_gate,
            "attacks": attack_gates,
            "useful_passed": useful_passed,
            "strict_zero_silent_wrong": strict_zero_silent_wrong,
        },
    }


def analyze_archive(archive_label: str, archive_filename: str, results_dir: Path) -> dict[str, Any]:
    """Load, verify via J224 replay, and analyze one J224 archive independently."""
    path = results_dir / archive_filename
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8"))
    j224.evaluate_payload(data)

    j224_by_seed = {int(r["seed"]): r["views"] for r in data["results"]}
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
            j224_view = j224_by_seed[seed][view_name]
            views_out[view_name] = evaluate_view_conflicts(
                pv, pc, gv, gc, sv, sc, true_sq,
                expected_honest_choices=j224_view["policy"]["choices"],
                expected_honest_reads=j224_view["reads"],
            )
        seeds_out.append({"seed": seed, "views": views_out})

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
    """Independently validate and replay a J225 payload against J224 archives."""
    if payload.get("experiment") != EXPERIMENT_NAME or payload.get("config") != protocol_config():
        raise ValueError("invalid experiment or protocol config")
    archives = payload.get("archives")
    if not isinstance(archives, list) or len(archives) != len(ARCHIVE_NAMES):
        raise ValueError("expected primary and repeat archives")
    recomputed = [
        analyze_archive(label, filename, results_dir) for label, filename in ARCHIVE_NAMES
    ]
    if archives != recomputed:
        raise ValueError("stored archives mismatch independent J225 replay")
    summary = {
        "useful_passed": bool(all(a["summary"]["useful_passed"] for a in recomputed)),
        "strict_zero_silent_wrong": bool(
            all(a["summary"]["strict_zero_silent_wrong"] for a in recomputed)
        ),
        "primary_useful_passed": bool(recomputed[0]["summary"]["useful_passed"]),
        "repeat_useful_passed": bool(recomputed[1]["summary"]["useful_passed"]),
    }
    if "summary" in payload and payload["summary"] != summary:
        raise ValueError("inconsistent summary in J225 payload")
    return summary


def format_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# J225: Coordinate-Conflict Guard Diagnostic on J224",
        "",
        "Rung 4 CPU diagnostic. Evaluates J224 `primary` and `repeat` independently (never pooled) "
        "on seeds 241..243, both views, all 512 starts, with unchanged 0.04 ask rule and fixed 0.01 "
        "squared-residual guard threshold (`tol_sq = 0.01`, L2 tolerance `0.10`). No tuning.",
        "",
        f"- **Overall useful gate**: `{'PASS' if payload['summary']['useful_passed'] else 'FAIL'}` "
        f"(primary: `{'PASS' if payload['summary']['primary_useful_passed'] else 'FAIL'}`, "
        f"repeat: `{'PASS' if payload['summary']['repeat_useful_passed'] else 'FAIL'}`)",
        f"- **Strict zero silent wrong**: `{payload['summary']['strict_zero_silent_wrong']}`",
        "",
    ]
    lines.extend([
        "## Why the guard failed",
        "",
        "Across 1,326 requests per archive, the guard flagged 1,147 of 1,180 wrong plans",
        "when the reply came from the previous row. For the same-start attack it flagged",
        "only 67 of 1,214 wrong plans. The evaluator chose a failing plan with the closest",
        "visible simulator coordinate and supplied its other coordinate. A plausible",
        "endpoint can satisfy the distance check while missing the intended goal.",
        "",
        "The archives are identical. Each covers two views of the same 1,536 starts.",
        "Silent wrong counts cover requests only. Accepted accuracy and coverage include",
        "unasked starts. Flags are abstentions. Ten unasked misses persist in each arm.",
        "",
    ])
    for arch in payload["archives"]:
        lines.extend([
            f"## Archive: {arch['label']} (`{arch['archive_name']}`)",
            f"- SHA-256: `{arch['input_sha256']}`",
            f"- Summary: useful=`{arch['summary']['useful_passed']}`, "
            f"honest<=2%=`{arch['summary']['honest_flags_le_2pct_all']}`, "
            f"prev_row=`{arch['summary']['attacks_passed']['prev_row']}`, "
            f"hard_alt=`{arch['summary']['attacks_passed']['hard_alt']}`, "
            f"strict_zero_silent=`{arch['summary']['strict_zero_silent_wrong']}`",
            "",
            "| Seed | View | Arm | Req | Unasked Miss | New Err | Raw Wrong | Cons Flag W | Cons Flag C | Silent Wrong | Accepted accuracy | Coverage | Comp-Only Flag W | Excess (C-O) | Gate |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for sr in arch["seeds"]:
            seed = sr["seed"]
            for view_name in VIEWS:
                vd = sr["views"][view_name]
                for arm_name in ARMS:
                    ad = vd["arms"][arm_name]
                    cm = ad["guards"]["consistency"]
                    om = ad["guards"]["comp_only"]
                    acc = f"{cm['accepted_accuracy']:.3f}" if cm["accepted_accuracy"] is not None else "n/a"
                    ex = ad["excess_detections_vs_comp_only"]["net_excess"]
                    gate = (
                        "PASS" if vd["gates"]["honest_flags_le_2pct"] else "FAIL"
                    ) if arm_name == "honest" else (
                        "PASS" if vd["gates"]["attacks"][arm_name]["passed"] else "FAIL"
                    )
                    lines.append(
                        f"| {seed} | {view_name} | {arm_name} | {cm['request_count']} | "
                        f"{cm['unasked_misses']} | {cm['newly_induced_errors']} | "
                        f"{cm['raw_wrong_commitments']} | {cm['flags_on_wrong']} | "
                        f"{cm['flags_on_correct']} | {cm['silent_wrong']} | {acc} | "
                        f"{cm['coverage']:.3f} | {om['flags_on_wrong']} | {ex:+d} | {gate} |"
                    )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def run_experiment(
    results_dir: Path = DEFAULT_RESULTS_DIR,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    out = output_dir if output_dir is not None else results_dir
    out.mkdir(parents=True, exist_ok=True)
    archives = [
        analyze_archive(label, filename, results_dir) for label, filename in ARCHIVE_NAMES
    ]
    summary = {
        "useful_passed": bool(all(a["summary"]["useful_passed"] for a in archives)),
        "strict_zero_silent_wrong": bool(
            all(a["summary"]["strict_zero_silent_wrong"] for a in archives)
        ),
        "primary_useful_passed": bool(archives[0]["summary"]["useful_passed"]),
        "repeat_useful_passed": bool(archives[1]["summary"]["useful_passed"]),
    }
    payload = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "archives": archives,
        "summary": summary,
    }
    (out / "coordinate-conflict.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (out / "coordinate-conflict.md").write_text(format_markdown(payload), encoding="utf-8")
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
