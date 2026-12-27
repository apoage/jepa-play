"""J375-rearm-eval: Held-out and DEV evaluation for learned rearming fits.

Reuses the J372 closed-loop rollout (``experiments.echo_rearm``) and the J373
pure-Python independent scorer (``experiments.echo_rearm_score``). Each
candidate arm is relabeled to ``"rearm"`` only when passed to J373 for scoring;
actual arm identities are preserved in the saved JSONL traces and summary.

CLI:
    python -m experiments.rearm_eval --root FIT_DIR --out NEW_DIR --held-out

The fit module (``experiments.rearm_fit``) is imported lazily only when no
injected ``loader`` callable is supplied.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from experiments import echo_rearm as j372
from experiments import echo_rearm_score as j373

EXPERIMENT_ID: str = "J375-rearm-eval"
DEV_SEEDS: Tuple[int, ...] = j372.DEV_SEEDS  # (1402,)
HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(376000, 376128))
FIT_SEEDS: Tuple[int, ...] = (2701, 2702, 2703)
FIT_ARMS: Tuple[str, ...] = ("connected", "blind")
SCHEDULES: Tuple[Tuple[int, int], ...] = j372.SCHEDULES

HELD_OUT_GROUP_THRESHOLD: int = 116
HELD_OUT_GAIN_THRESHOLD: int = 26

CONTROL_ARMS: Tuple[str, ...] = (
    "baseline",
    "reset",
    "equality",
    "repeat",
    "authored_rearm",
)

LoaderFn = Callable[..., Mapping[str, Any]]


def _default_load_frozen(
    root: Path,
    arm: str,
    seed: int,
    *,
    initial: bool = False,
) -> Mapping[str, Any]:
    """Lazily import ``experiments.rearm_fit.load_frozen``."""
    from experiments import rearm_fit

    return rearm_fit.load_frozen(root, arm, seed, initial=initial)


def candidate_arm_name(arm: str, seed: int, *, initial: bool) -> str:
    """Return the canonical saved arm identity for one fit checkpoint."""
    stage = "initial" if initial else "final"
    return f"{arm}_{stage}_{int(seed)}"


def _relabel_rows(rows: Sequence[Mapping[str, Any]], new_arm: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["arm"] = new_arm
        out.append(item)
    return out


def _build_cases(
    seeds: Sequence[int],
    schedules: Sequence[Tuple[int, int]],
    *,
    echo_world: Any,
    branch_env: Any,
) -> Dict[Tuple[int, int], List[Tuple[int, int, int, int, int, int, int, np.ndarray, np.ndarray]]]:
    by_sched: Dict[
        Tuple[int, int],
        List[Tuple[int, int, int, int, int, int, int, np.ndarray, np.ndarray]],
    ] = {}
    for d1, d2 in schedules:
        cases: List[Tuple[int, int, int, int, int, int, int, np.ndarray, np.ndarray]] = []
        for s in seeds:
            for o1, g1, o2, g2 in j372.BINARY_PAIRS:
                f1, f2 = j372._build_pair_frames(
                    s, d1, d2, o1, g1, o2, g2,
                    echo_world=echo_world,
                    branch_env=branch_env,
                )
                cases.append((int(s), int(d1), int(d2), o1, g1, o2, g2, f1, f2))
        by_sched[(int(d1), int(d2))] = cases
    return by_sched


def _run_neural_arm(
    arm_name: str,
    params: Mapping[str, Any],
    cases_by_sched: Mapping[
        Tuple[int, int],
        Sequence[Tuple[int, int, int, int, int, int, int, np.ndarray, np.ndarray]],
    ],
    *,
    reset_between: bool = False,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for cases in cases_by_sched.values():
        rows.extend(
            j372._run_neural_schedule_batch(
                arm_name, params, cases, reset_between=reset_between
            )
        )
    return rows


def _run_script_arm_all(
    arm_name: str,
    cases_by_sched: Mapping[
        Tuple[int, int],
        Sequence[Tuple[int, int, int, int, int, int, int, np.ndarray, np.ndarray]],
    ],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for cases in cases_by_sched.values():
        for s, d1_i, d2_i, o1, g1, o2, g2, f1, f2 in cases:
            acts = j372._run_script_arm(arm_name, f1, f2, o1, g1, o2, g2)
            rows.append(
                {
                    "arm": arm_name,
                    "s": int(s),
                    "d1": int(d1_i),
                    "d2": int(d2_i),
                    "o1": int(o1),
                    "g1": int(g1),
                    "o2": int(o2),
                    "g2": int(g2),
                    "actions": acts,
                }
            )
    return rows


def _score_candidate(
    candidate_rows: Sequence[Mapping[str, Any]],
    control_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    seeds: Sequence[int],
    *,
    group_threshold: int,
    gain_threshold: int,
) -> Dict[str, Any]:
    """Score one candidate by relabeling it to ``"rearm"`` inside J373 only."""
    combined: List[Dict[str, Any]] = []
    combined.extend(dict(r) for r in control_rows["baseline"])
    combined.extend(_relabel_rows(candidate_rows, "rearm"))
    combined.extend(dict(r) for r in control_rows["reset"])
    combined.extend(dict(r) for r in control_rows["equality"])
    combined.extend(dict(r) for r in control_rows["repeat"])
    return j373.score(
        combined,
        seeds=seeds,
        group_threshold=group_threshold,
        gain_threshold=gain_threshold,
    )


def evaluate(
    root: Path | str,
    out: Path | str,
    *,
    held_out: bool = False,
    loader: Optional[LoaderFn] = None,
    seeds: Optional[Sequence[int]] = None,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    schedules: Sequence[Tuple[int, int]] = SCHEDULES,
    group_threshold: Optional[int] = None,
    gain_threshold: Optional[int] = None,
    echo_world: Any = None,
    branch_env: Any = None,
) -> Path:
    """Evaluate frozen connected/blind fits (initial + final) against J372 controls.

    Writes ``traces.jsonl`` (with actual arm identities) and ``summary.json``
    inside ``out``. Refuses to overwrite an existing ``out`` directory.
    """
    out_dir = Path(out)
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")

    root_path = Path(root)
    load_fn = loader if loader is not None else _default_load_frozen

    seed_list = tuple(int(s) for s in (seeds if seeds is not None else (HELD_OUT_SEEDS if held_out else DEV_SEEDS)))
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    n_seeds = len(seed_list)
    if group_threshold is None:
        group_threshold = HELD_OUT_GROUP_THRESHOLD if n_seeds == 128 else n_seeds
    if gain_threshold is None:
        gain_threshold = HELD_OUT_GAIN_THRESHOLD if n_seeds == 128 else 0

    # Validate the complete frozen set before constructing any evaluation world.
    frozen = {
        (arm, int(seed), initial): load_fn(root_path, arm, int(seed), initial=initial)
        for seed in fit_seeds
        for arm in FIT_ARMS
        for initial in (True, False)
    }
    ew = echo_world if echo_world is not None else j372._load_echo_world()
    be = branch_env if branch_env is not None else j372._load_branch_env()

    cases_by_sched = _build_cases(seed_list, schedules, echo_world=ew, branch_env=be)

    baseline_params = j372.build_baseline_params()
    authored_rearm_params = j372.build_rearm_params()

    control_rows: Dict[str, List[Dict[str, Any]]] = {
        "baseline": _run_neural_arm("baseline", baseline_params, cases_by_sched, reset_between=False),
        "reset": _run_neural_arm("reset", baseline_params, cases_by_sched, reset_between=True),
        "equality": _run_script_arm_all("equality", cases_by_sched),
        "repeat": _run_script_arm_all("repeat", cases_by_sched),
        "authored_rearm": _run_neural_arm("authored_rearm", authored_rearm_params, cases_by_sched, reset_between=False),
    }

    authored_scored = _score_candidate(
        control_rows["authored_rearm"],
        control_rows,
        seed_list,
        group_threshold=group_threshold,
        gain_threshold=gain_threshold,
    )
    control_metrics: Dict[str, Any] = {
        "baseline": authored_scored["arms"]["baseline"],
        "reset": authored_scored["arms"]["reset"],
        "equality": authored_scored["arms"]["equality"],
        "repeat": authored_scored["arms"]["repeat"],
        "authored_rearm": authored_scored["arms"]["rearm"],
    }
    controls_pass: Dict[str, bool] = {
        "authored_rearm_perfect": control_metrics["authored_rearm"]["all_64_groups"] == n_seeds,
        "reset_perfect": control_metrics["reset"]["all_64_groups"] == n_seeds,
        "equality_perfect": control_metrics["equality"]["all_64_groups"] == n_seeds,
        "baseline_zero": control_metrics["baseline"]["all_64_groups"] == 0,
        "repeat_zero": control_metrics["repeat"]["all_64_groups"] == 0,
    }
    all_controls_pass = all(controls_pass.values())

    all_trace_rows: List[Dict[str, Any]] = []
    for arm_name in CONTROL_ARMS:
        all_trace_rows.extend(control_rows[arm_name])

    fits_out: Dict[str, Any] = {}
    for fit_seed in fit_seeds:
        seed_i = int(fit_seed)
        arm_metrics: Dict[str, Any] = {}
        arm_identities: Dict[str, str] = {}

        for arm in FIT_ARMS:
            for initial in (True, False):
                stage = "initial" if initial else "final"
                key = f"{arm}_{stage}"
                arm_id = candidate_arm_name(arm, seed_i, initial=initial)
                params = frozen[arm, seed_i, initial]
                rows = _run_neural_arm(arm_id, params, cases_by_sched, reset_between=False)
                all_trace_rows.extend(rows)

                scored = _score_candidate(
                    rows,
                    control_rows,
                    seed_list,
                    group_threshold=group_threshold,
                    gain_threshold=gain_threshold,
                )
                arm_metrics[key] = scored["arms"]["rearm"]
                arm_identities[key] = arm_id

        init_conn = arm_metrics["connected_initial"]["all_64_groups"]
        final_conn = arm_metrics["connected_final"]["all_64_groups"]
        final_blind = arm_metrics["blind_final"]["all_64_groups"]

        gain_vs_initial = final_conn - init_conn
        gain_vs_blind = final_conn - final_blind

        primary_meets_groups = final_conn >= group_threshold
        primary_meets_gain = gain_vs_initial >= gain_threshold
        primary_pass = (
            primary_meets_groups
            and primary_meets_gain
            and all_controls_pass
        )
        secondary_pass = gain_vs_blind >= gain_threshold

        fits_out[str(seed_i)] = {
            "fit_seed": seed_i,
            "arm_identities": arm_identities,
            "arms": arm_metrics,
            "primary": {
                "connected_final_groups": final_conn,
                "connected_initial_groups": init_conn,
                "gain_over_initial": gain_vs_initial,
                "group_threshold": group_threshold,
                "gain_threshold": gain_threshold,
                "meets_group_threshold": primary_meets_groups,
                "meets_gain_threshold": primary_meets_gain,
                "all_controls_pass": all_controls_pass,
                "pass": primary_pass,
            },
            "secondary": {
                "connected_final_groups": final_conn,
                "blind_final_groups": final_blind,
                "gain_over_blind": gain_vs_blind,
                "gain_threshold": gain_threshold,
                "pass": secondary_pass,
            },
        }

    overall_primary_pass = all(entry["primary"]["pass"] for entry in fits_out.values())
    overall_secondary_pass = all(entry["secondary"]["pass"] for entry in fits_out.values())

    summary: Dict[str, Any] = {
        "experiment": EXPERIMENT_ID,
        "held_out": bool(held_out),
        "seeds": [seed_list[0], seed_list[-1]],
        "n_seeds": n_seeds,
        "fit_seeds": [int(s) for s in fit_seeds],
        "schedules": [list(p) for p in schedules],
        "thresholds": {
            "group_threshold": group_threshold,
            "gain_threshold": gain_threshold,
        },
        "controls": controls_pass,
        "all_controls_pass": all_controls_pass,
        "control_arms": control_metrics,
        "fits": fits_out,
        "primary_pass": overall_primary_pass,
        "secondary_pass": overall_secondary_pass,
        "pass": overall_primary_pass,
    }

    out_dir.mkdir(parents=True, exist_ok=False)
    traces_path = out_dir / "traces.jsonl"
    with traces_path.open("w", encoding="utf-8") as fh:
        for row in all_trace_rows:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")

    summary_path = out_dir / "summary.json"
    with summary_path.open("x", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)
        fh.write("\n")

    return summary_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("--root", type=Path, required=True, help="Directory of frozen fit checkpoints")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument(
        "--held-out",
        action="store_true",
        required=True,
        help="Explicit scored held-out mode (seeds 376000..376127).",
    )
    args = parser.parse_args(argv)
    evaluate(args.root, args.out, held_out=bool(args.held_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
