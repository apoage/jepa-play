"""J408-joint-eval: Combined closed-loop evaluator for Gate B joint controller.

Evaluates the 6 fitted parameter dicts (plain/stable x 2901/2902/2903) across:
  1. Revision (reusing ``experiments.revise_eval.evaluate`` and ``_write_outputs``)
  2. Memory (reusing ``experiments.memory_eval.evaluate`` per fit, plus direct
     main-trace READ/scan auditing)
  3. Stream (calling ``experiments.joint_stream.audit`` per fit)

Lazy sibling imports only for J406-J409 modules (never imported at module load).

CLI:
  python -m experiments.joint_eval --root FIT_DIR --out NEW_DIR --held-out
"""

from __future__ import annotations

import argparse
import importlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from jepa_play import read_action

EXPERIMENT_ID: str = "J408-joint-eval"

ARMS: Tuple[str, ...] = ("plain", "stable")
DEFAULT_FIT_SEEDS: Tuple[int, ...] = (2901, 2902, 2903)

REVISION_HELD_OUT_SEED: int = 408000
REVISION_HELD_OUT_N: int = 32
REVISION_DELAYS: Tuple[int, ...] = (1, 2, 3)

MEMORY_HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(408100, 408132))
STREAM_HELD_OUT_SEED: int = 408100

COMPLETE_MODES: frozenset[str] = frozenset({"offline_complete", "online_complete"})


def _load_joint_fit() -> Any:
    return importlib.import_module("experiments.joint_fit")


def _load_joint_stream() -> Any:
    return importlib.import_module("experiments.joint_stream")


def _load_revise_eval() -> Any:
    return importlib.import_module("experiments.revise_eval")


def _load_memory_eval() -> Any:
    return importlib.import_module("experiments.memory_eval")


def expected_fit_keys(fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS) -> Tuple[str, ...]:
    return tuple(f"{arm}_{int(seed)}" for arm in ARMS for seed in fit_seeds)


def validate_fit_keys(
    fits: Mapping[str, Any],
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
) -> Tuple[str, ...]:
    expected = expected_fit_keys(fit_seeds)
    actual = set(fits.keys())
    if actual != set(expected):
        missing = sorted(set(expected) - actual)
        extra = sorted(actual - set(expected))
        raise ValueError(
            f"Expected fit keys {expected}, got {tuple(sorted(actual))}; "
            f"missing={missing}, extra={extra}"
        )
    return expected


def audit_memory_trace_reads(trace_path: Path, seeds=None) -> Dict[str, Any]:
    """Count READs and row scans by mode directly from main-variant trace rows."""
    reads_by_mode: Dict[str, int] = defaultdict(int)
    scans_by_mode: Dict[str, int] = defaultdict(int)
    episodes_by_mode: Dict[str, int] = defaultdict(int)
    complete_case_reads: int = 0
    main_episodes: int = 0

    if seeds is not None:
        from itertools import product
        from experiments.memory_world import MODES, ONLINE_MODES
        remaining = set(product(seeds, (1, 2, 3), (0, 1), (0, 1), MODES))
        if not remaining:
            raise ValueError("Empty evaluation grid")
    with trace_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("variant") != "main":
                continue
            mode = str(row["mode"])
            reads = int(row["reads"])
            scans = int(row["scans"])
            if seeds is not None:
                key = tuple(row[k] for k in ("seed", "delay", "order", "goal", "mode"))
                if key not in remaining:
                    raise ValueError("Unexpected or duplicate main episode")
                remaining.remove(key)
                if reads != row["actions"].count(read_action.READ) or scans != (8 * reads if mode in ONLINE_MODES else 0):
                    raise ValueError("Trace read accounting mismatch")
            main_episodes += 1
            episodes_by_mode[mode] += 1
            reads_by_mode[mode] += reads
            scans_by_mode[mode] += scans
            if mode in COMPLETE_MODES and reads > 0:
                complete_case_reads += reads

    if seeds is not None and remaining:
        raise ValueError("Incomplete memory evaluation grid")
    return {
        "main_episodes": main_episodes,
        "episodes_by_mode": dict(sorted(episodes_by_mode.items())),
        "reads_by_mode": dict(sorted(reads_by_mode.items())),
        "scans_by_mode": dict(sorted(scans_by_mode.items())),
        "total_reads": int(sum(reads_by_mode.values())),
        "total_scans": int(sum(scans_by_mode.values())),
        "complete_case_reads": int(complete_case_reads),
        "zero_complete_case_reads": bool(complete_case_reads == 0),
    }


def evaluate_and_write(
    *,
    fits: Mapping[str, Any],
    out_dir: Path,
    hashes: Optional[Mapping[str, str]] = None,
    revision_seed: int = REVISION_HELD_OUT_SEED,
    revision_n: int = REVISION_HELD_OUT_N,
    revision_delays: Sequence[int] = REVISION_DELAYS,
    memory_seeds: Iterable[int] = MEMORY_HELD_OUT_SEEDS,
    stream_seed: int = STREAM_HELD_OUT_SEED,
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
) -> Dict[str, Any]:
    """Run revision, memory, and stream evaluations and write all outputs.

    Refuses to overwrite an existing ``out_dir``.
    """
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists (no overwrites): {out_dir}")

    keys = validate_fit_keys(fits, fit_seeds)
    memory_seed_list = [int(s) for s in memory_seeds]
    if not memory_seed_list:
        raise ValueError("memory_seeds must be non-empty")

    if hashes is None:
        param_hashes = {k: read_action.param_fingerprint(fits[k]) for k in keys}
    else:
        param_hashes = {k: str(hashes[k]) for k in keys}

    revise_eval_mod = _load_revise_eval()
    memory_eval_mod = _load_memory_eval()
    joint_stream_mod = _load_joint_stream()

    out_dir.mkdir(parents=True, exist_ok=False)

    # 1. Revision: run once across all fits and archive under out_dir / "revision"
    rev_result = revise_eval_mod.evaluate(
        fits=dict(fits),
        seed=int(revision_seed),
        n=int(revision_n),
        delays=tuple(int(d) for d in revision_delays),
        fit_seeds=tuple(int(s) for s in fit_seeds),
    )
    rev_result["summary"].setdefault("fingerprints", {})["params"] = param_hashes
    revise_eval_mod._write_outputs(out_dir / "revision", rev_result)

    # 2. Memory: run per fit, save memory/{key}.jsonl and {key}.json, audit READs/scans
    memory_dir = out_dir / "memory"
    memory_dir.mkdir(parents=True, exist_ok=False)
    memory_summaries: Dict[str, Dict[str, Any]] = {}
    memory_audits: Dict[str, Dict[str, Any]] = {}
    for key in keys:
        trace_path = memory_dir / f"{key}.jsonl"
        mem_summary = memory_eval_mod.evaluate(
            params=fits[key],
            seeds=memory_seed_list,
            trace_file=trace_path,
        )
        read_audit = audit_memory_trace_reads(trace_path, memory_seed_list)
        mem_summary["read_audit"] = read_audit
        (memory_dir / f"{key}.json").write_text(
            json.dumps(mem_summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        memory_summaries[key] = mem_summary
        memory_audits[key] = read_audit

    # 3. Stream: run per fit and save stream/{key}.json
    stream_dir = out_dir / "stream"
    stream_dir.mkdir(parents=True, exist_ok=False)
    stream_results: Dict[str, Dict[str, Any]] = {}
    for key in keys:
        st_res = joint_stream_mod.audit(fits[key], seed=int(stream_seed))
        if not isinstance(st_res, dict) or type(st_res.get("passed")) is not bool:
            raise ValueError(
                f"joint_stream.audit for {key} must return a dict with 'passed' bool"
            )
        (stream_dir / f"{key}.json").write_text(
            json.dumps(st_res, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        stream_results[key] = st_res

    # 4. Aggregate per-arm gates
    gate_by_arm: Dict[str, Dict[str, Any]] = {}
    for arm in ARMS:
        arm_keys = [f"{arm}_{int(s)}" for s in fit_seeds]
        rev_arm = rev_result["summary"]["gate"][arm]
        rev_ok = bool(rev_arm["passed"])

        fit_breakdown: Dict[str, Dict[str, Any]] = {}
        mem_ok = True
        zero_complete_ok = True
        stream_ok = True
        for key in arm_keys:
            m_pass = bool(memory_summaries[key]["verdict"]["pass"])
            zc_ok = bool(memory_audits[key]["zero_complete_case_reads"])
            s_pass = bool(stream_results[key]["passed"])
            if not m_pass:
                mem_ok = False
            if not zc_ok:
                zero_complete_ok = False
            if not s_pass:
                stream_ok = False
            fit_breakdown[key] = {
                "revision_passed": bool(rev_arm["fits"][key]["passed"]),
                "memory_passed": m_pass,
                "zero_complete_case_reads": zc_ok,
                "complete_case_reads": int(memory_audits[key]["complete_case_reads"]),
                "stream_passed": s_pass,
            }

        gate_by_arm[arm] = {
            "passed": bool(rev_ok and mem_ok and zero_complete_ok and stream_ok),
            "revision_passed": rev_ok,
            "memory_passed": mem_ok,
            "zero_complete_case_reads": zero_complete_ok,
            "stream_passed": stream_ok,
            "fits": fit_breakdown,
        }

    if gate_by_arm["plain"]["passed"] and gate_by_arm["stable"]["passed"]:
        recommendation = "prefer_plain"
    elif gate_by_arm["stable"]["passed"] and not gate_by_arm["plain"]["passed"]:
        recommendation = "prioritize_stable"
    elif gate_by_arm["plain"]["passed"] and not gate_by_arm["stable"]["passed"]:
        recommendation = "plain_passed_only"
    else:
        recommendation = "neither_passed_localize_first_interference"

    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "revision_seed": int(revision_seed),
        "revision_n": int(revision_n),
        "revision_delays": [int(d) for d in revision_delays],
        "memory_seeds": memory_seed_list,
        "stream_seed": int(stream_seed),
        "fit_seeds": [int(s) for s in fit_seeds],
        "fingerprints": {
            "params": param_hashes,
            "revision_inputs_sha256": rev_result["summary"]["fingerprints"].get("inputs_sha256"),
        },
        "revision": rev_result["summary"],
        "memory": {
            key: {
                "verdict": memory_summaries[key]["verdict"],
                "read_audit": memory_audits[key],
            }
            for key in keys
        },
        "stream": {
            key: {
                "passed": bool(stream_results[key]["passed"]),
                "result": stream_results[key],
            }
            for key in keys
        },
        "gate": gate_by_arm,
        "recommendation": recommendation,
    }

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("--root", type=Path, required=True, help="Directory with fitted params")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--held-out", action="store_true", required=True)
    args = parser.parse_args(argv)

    if args.out.exists():
        raise FileExistsError(f"Output directory already exists (no overwrites): {args.out}")

    import jax

    jax.config.update("jax_default_matmul_precision", "highest")

    fits = _load_joint_fit().load_all(args.root)
    keys = validate_fit_keys(fits, DEFAULT_FIT_SEEDS)
    hashes = {k: read_action.param_fingerprint(fits[k]) for k in keys}

    evaluate_and_write(
        fits=fits,
        out_dir=args.out,
        hashes=hashes,
        revision_seed=REVISION_HELD_OUT_SEED,
        revision_n=REVISION_HELD_OUT_N,
        revision_delays=REVISION_DELAYS,
        memory_seeds=MEMORY_HELD_OUT_SEEDS,
        stream_seed=STREAM_HELD_OUT_SEED,
        fit_seeds=DEFAULT_FIT_SEEDS,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
