"""J458-tail-transfer: Evaluation wrapper comparing probe vs stop fits.

Evaluates frozen J444-architecture ``probe`` and ``stop`` fits loaded via
lazy ``experiments.tail_fit.load_all(Path(root), curriculum)`` on fresh
held-out seed ``458000`` (n=32, delays=(1, 2, 3), both sides, five modes;
4800 rows per arm) using ``experiments.hidden_tail_run.run_eval`` and
``experiments.hidden_tail_score.score_rows``.

Decision gates (fixed before scoring):
  - For EACH primary probe fit (``rotated_2901:feedback``,
    ``rotated_2902:feedback``, ``rotated_2903:feedback``):
      * shallow pairs >= 0.90
      * unseen deep pairs >= 0.90
      * immediate success >= 0.95
      * unsupported == 0
      * deep pair gain over matched stop fit >= 0.20 (20 pp)
  - ``script:probe`` ceiling is 1.0 on overall/shallow/deep with 0 unsupported
    in BOTH arms.
  - All ``script:*`` rows are byte-for-byte / structurally identical across
    ``probe.jsonl`` and ``stop.jsonl``.

Never overwrites an existing output directory or output files.

CLI:
    python -m experiments.tail_transfer --probe DIR --stop DIR --out NEW_DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

EXPERIMENT_ID: str = "J458-tail-transfer"
HELD_OUT_SEED: int = 458000
HELD_OUT_N: int = 32
HELD_OUT_DELAYS: Tuple[int, ...] = (1, 2, 3)

EXPECTED_POLICIES: Tuple[str, ...] = ("rotated_2901", "rotated_2902", "rotated_2903")
MODEL_VARIANT: str = "feedback"
MODEL_LABELS: Tuple[str, ...] = tuple(f"{p}:{MODEL_VARIANT}" for p in EXPECTED_POLICIES)
SCRIPT_POLICY: str = "script"

SHALLOW_PAIR_MIN: float = 0.90
DEEP_PAIR_MIN: float = 0.90
IMMEDIATE_MIN: float = 0.95
DEEP_GAIN_VS_STOP_MIN: float = 0.20

PROBE_JSONL_NAME: str = "probe.jsonl"
STOP_JSONL_NAME: str = "stop.jsonl"
REPORT_JSON_NAME: str = "report.json"


def _get_tail_fit():
    from experiments import tail_fit

    return tail_fit


def _get_hidden_tail_run():
    from experiments import hidden_tail_run

    return hidden_tail_run


def _get_hidden_tail_score():
    from experiments import hidden_tail_score

    return hidden_tail_score


def _refuse_overwrite_dir(out_dir: Path) -> None:
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")
    for name in (PROBE_JSONL_NAME, STOP_JSONL_NAME, REPORT_JSON_NAME):
        target = out_dir / name
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite existing output file: {target}")


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _script_rows_map(rows: Iterable[Mapping[str, Any]]) -> Dict[Tuple[Any, ...], Dict[str, Any]]:
    result: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for row in rows:
        if row.get("policy") == SCRIPT_POLICY:
            key = row.get("key")
            variant = row.get("variant")
            ident = (SCRIPT_POLICY, variant, tuple(key) if isinstance(key, list) else key)
            if ident in result:
                raise ValueError(f"duplicate script row {ident}")
            result[ident] = dict(row)
    return result


def check_script_rows_match(
    probe_rows: Iterable[Mapping[str, Any]],
    stop_rows: Iterable[Mapping[str, Any]],
) -> Tuple[bool, Optional[str]]:
    """Verify that ``script:*`` rows match identically across both arms."""
    probe_scripts = _script_rows_map(probe_rows)
    stop_scripts = _script_rows_map(stop_rows)
    if not probe_scripts or not stop_scripts:
        return False, "missing script rows in one or both arms"
    if probe_scripts.keys() != stop_scripts.keys():
        only_probe = len(set(probe_scripts) - set(stop_scripts))
        only_stop = len(set(stop_scripts) - set(probe_scripts))
        return False, f"script row key mismatch: only_probe={only_probe}, only_stop={only_stop}"
    for ident in sorted(probe_scripts.keys()):
        if probe_scripts[ident] != stop_scripts[ident]:
            return False, f"script row mismatch for {ident}"
    return True, None


def evaluate_comparison_gates(
    probe_report: Mapping[str, Any],
    stop_report: Mapping[str, Any],
    *,
    script_rows_match: bool,
    script_match_error: Optional[str] = None,
    model_labels: Sequence[str] = MODEL_LABELS,
) -> Dict[str, Any]:
    """Compute pre-registered J458 comparison gates from scored reports."""
    probe_labels = probe_report.get("labels", {})
    stop_labels = stop_report.get("labels", {})

    probe_ceiling_probe = probe_report.get("probe_ceiling_ok") is True
    probe_ceiling_stop = stop_report.get("probe_ceiling_ok") is True
    probe_ceiling_ok = probe_ceiling_probe and probe_ceiling_stop

    per_policy: Dict[str, Dict[str, Any]] = {}
    all_policies_pass = True

    for label in model_labels:
        p_info = probe_labels.get(label)
        s_info = stop_labels.get(label)
        if p_info is None or s_info is None:
            per_policy[label] = {
                "present_in_both": False,
                "shallow_pair_rate": 0.0,
                "deep_pair_rate": 0.0,
                "stop_deep_pair_rate": 0.0,
                "immediate_rate": 0.0,
                "unsupported": None,
                "deep_gain_vs_stop": None,
                "shallow_pair_ge_90": False,
                "deep_pair_ge_90": False,
                "immediate_ge_95": False,
                "zero_unsupported": False,
                "deep_gain_vs_stop_ge_20pp": False,
                "diagnosis": "missing_policy",
                "pass": False,
            }
            all_policies_pass = False
            continue

        shallow_rate = float(p_info["pairs"]["shallow"]["rate"])
        deep_rate = float(p_info["pairs"]["deep"]["rate"])
        stop_deep_rate = float(s_info["pairs"]["deep"]["rate"])
        imm_rate = float(p_info["by_mode"].get("immediate", {}).get("success_rate", 0.0))
        unsupported = int(p_info["overall"]["unsupported"])
        deep_gain = deep_rate - stop_deep_rate

        shallow_ok = shallow_rate >= SHALLOW_PAIR_MIN
        deep_ok = deep_rate >= DEEP_PAIR_MIN
        imm_ok = imm_rate >= IMMEDIATE_MIN
        unsupported_ok = unsupported == 0
        gain_ok = deep_gain >= DEEP_GAIN_VS_STOP_MIN

        if shallow_ok and deep_ok:
            diagnosis = "transfer_ok"
        elif shallow_ok and not deep_ok:
            diagnosis = "isolate_missing_recurrent_reuse"
        else:
            diagnosis = "check_loss_allocation"

        passed = shallow_ok and deep_ok and imm_ok and unsupported_ok and gain_ok
        if not passed:
            all_policies_pass = False

        per_policy[label] = {
            "present_in_both": True,
            "shallow_pair_rate": shallow_rate,
            "deep_pair_rate": deep_rate,
            "stop_deep_pair_rate": stop_deep_rate,
            "immediate_rate": imm_rate,
            "unsupported": unsupported,
            "deep_gain_vs_stop": deep_gain,
            "shallow_pair_ge_90": shallow_ok,
            "deep_pair_ge_90": deep_ok,
            "immediate_ge_95": imm_ok,
            "zero_unsupported": unsupported_ok,
            "deep_gain_vs_stop_ge_20pp": gain_ok,
            "diagnosis": diagnosis,
            "pass": passed,
        }

    overall_pass = bool(all_policies_pass and probe_ceiling_ok and script_rows_match)
    return {
        "thresholds": {
            "shallow_pair_min": SHALLOW_PAIR_MIN,
            "deep_pair_min": DEEP_PAIR_MIN,
            "immediate_min": IMMEDIATE_MIN,
            "unsupported_max": 0,
            "deep_gain_vs_stop_min": DEEP_GAIN_VS_STOP_MIN,
        },
        "probe_ceiling_ok": probe_ceiling_ok,
        "probe_ceiling_by_arm": {
            "probe": probe_ceiling_probe,
            "stop": probe_ceiling_stop,
        },
        "script_rows_match": bool(script_rows_match),
        "script_match_error": script_match_error,
        "per_policy": per_policy,
        "all_policies_pass": all_policies_pass,
        "pass": overall_pass,
    }


def run_transfer_eval(
    probe_dir: Path | str,
    stop_dir: Path | str,
    out_dir: Path | str,
    *,
    seed: int = HELD_OUT_SEED,
    n: int = HELD_OUT_N,
    delays: Sequence[int] = HELD_OUT_DELAYS,
    held_out: bool = True,
    load_all_fn: Optional[Callable[[Path, str], Mapping[str, Mapping[str, Any]]]] = None,
    run_eval_fn: Optional[Callable[..., int]] = None,
    score_rows_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run paired probe vs stop evaluation and write JSONL + report artifacts."""
    out_path = Path(out_dir)
    _refuse_overwrite_dir(out_path)

    resolver_load_all = _get_tail_fit().load_all if load_all_fn is None else load_all_fn
    resolver_run_eval = _get_hidden_tail_run().run_eval if run_eval_fn is None else run_eval_fn
    resolver_score_rows = (
        _get_hidden_tail_score().score_rows if score_rows_fn is None else score_rows_fn
    )

    probe_policies = resolver_load_all(Path(probe_dir), "probe")
    stop_policies = resolver_load_all(Path(stop_dir), "stop")

    out_path.mkdir(parents=True, exist_ok=False)
    probe_jsonl = out_path / PROBE_JSONL_NAME
    stop_jsonl = out_path / STOP_JSONL_NAME
    report_json = out_path / REPORT_JSON_NAME

    probe_count = resolver_run_eval(
        probe_policies,
        out_path=probe_jsonl,
        seed=int(seed),
        n=int(n),
        delays=tuple(int(d) for d in delays),
    )
    stop_count = resolver_run_eval(
        stop_policies,
        out_path=stop_jsonl,
        seed=int(seed),
        n=int(n),
        delays=tuple(int(d) for d in delays),
    )

    probe_rows = _load_jsonl(probe_jsonl)
    stop_rows = _load_jsonl(stop_jsonl)

    probe_report = resolver_score_rows(
        probe_rows,
        held_out=held_out,
        seed=int(seed),
        n=int(n),
        delays=tuple(int(d) for d in delays),
    )
    stop_report = resolver_score_rows(
        stop_rows,
        held_out=held_out,
        seed=int(seed),
        n=int(n),
        delays=tuple(int(d) for d in delays),
    )

    scripts_ok, scripts_err = check_script_rows_match(probe_rows, stop_rows)
    comparison = evaluate_comparison_gates(
        probe_report,
        stop_report,
        script_rows_match=scripts_ok,
        script_match_error=scripts_err,
    )

    report: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "seed": int(seed),
        "n": int(n),
        "delays": [int(d) for d in delays],
        "held_out": bool(held_out),
        "row_counts": {
            "probe": int(probe_count),
            "stop": int(stop_count),
        },
        "probe": probe_report,
        "stop": stop_report,
        "comparison": comparison,
    }

    with report_json.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")

    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.tail_transfer",
        description=f"{EXPERIMENT_ID} probe vs stop held-out evaluation wrapper.",
    )
    parser.add_argument(
        "--probe",
        type=Path,
        required=True,
        help="Directory with probe-curriculum fit checkpoints.",
    )
    parser.add_argument(
        "--stop",
        type=Path,
        required=True,
        help="Directory with stop-curriculum fit checkpoints.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for probe.jsonl, stop.jsonl, and report.json.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        report = run_transfer_eval(args.probe, args.stop, args.out)
    except FileExistsError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    passed = report["comparison"]["pass"]
    print(f"wrote {EXPERIMENT_ID} report to {args.out / REPORT_JSON_NAME} (pass={passed})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
