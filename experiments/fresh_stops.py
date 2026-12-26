"""J213: Fresh stops — does J212 stopping transfer to freshly trained worlds?

Roadmap 05, rung 5. Prospective replication of the frozen J212 local stopping
policy on freshly trained J204 planners (seeds 232, 233, 234) using J204 marker
and relevant sets from 229, 230, 231 respectively, direction by new seed parity.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.fresh_stops \\
        [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import reply_check as j204
from experiments import second_bit as j212

EXPERIMENT_NAME = "J213-fresh-stops"
SEEDS = (232, 233, 234)
SOURCE_SEED_MAP = {232: 229, 233: 230, 234: 231}

FRESH_SEED_SPECS: dict[int, dict[str, Any]] = {
    new_seed: {
        "markers": tuple(j204.SEED_SPECS[old_seed]["markers"]),
        "relevant_xy": tuple(j204.SEED_SPECS[old_seed]["relevant_xy"]),
    }
    for new_seed, old_seed in SOURCE_SEED_MAP.items()
}

STRUCTURAL_GATES = (
    "split_passed",
    "balanced_side_axis",
    "avg_sample_count_200",
    "oracle_perfect",
    "subset_and_direction_correct",
    "all_requests_correct",
    "all_reply_bins_correct",
    "full_coverage",
    "one_read_per_case",
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


def protocol_config() -> dict[str, Any]:
    """Return the canonical J213 protocol configuration."""
    return {
        "experiment": EXPERIMENT_NAME,
        "seeds": list(SEEDS),
        "source_seed_map": {str(k): v for k, v in SOURCE_SEED_MAP.items()},
        "seed_specs_renderer_only": {
            str(s): {
                "markers": list(spec["markers"]),
                "relevant_xy": list(spec["relevant_xy"]),
            }
            for s, spec in FRESH_SEED_SPECS.items()
        },
        "j204_structural_gates": list(STRUCTURAL_GATES),
        "j204_upstream": {
            "arm": j204.ARM,
            "blank_token": j204.BLANK_TOKEN,
            "reply_arms_bin_shift": dict(j204.REPLY_ARMS),
            "avg_start_step_zero_based": j204.AVG_START_STEP,
            "avg_end_step_zero_based_exclusive": j204.AVG_END_STEP,
            "avg_sample_count": j204.AVG_COUNT,
        },
        "j212_policy": j212.protocol_config(),
    }


def evaluate_seed_records(seed_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate J204 structural gates + distinct fits, then run unmodified J212 eval."""
    if len(seed_records) != len(SEEDS):
        raise ValueError(f"expected {len(SEEDS)} seed records, got {len(seed_records)}")
    seed_ids = [int(r["seed"]) for r in seed_records]
    if tuple(seed_ids) != SEEDS:
        raise ValueError(f"unexpected seed order: {seed_ids}")

    j204_evals = []
    j212_results = []
    per_seed_structural = []

    for rec in seed_records:
        seed = int(rec["seed"])
        spec = FRESH_SEED_SPECS[seed]
        ev = j204.evaluate_seed_record(rec, spec=spec)
        j204_evals.append(ev)

        sg = {k: bool(ev["gates"][k]) for k in STRUCTURAL_GATES}
        sg_pass = bool(all(sg.values()))
        per_seed_structural.append({
            "seed": seed,
            "gates": sg,
            "passed": sg_pass,
        })

        # Score ONLY J204 honest predicted squared distances; never use corrupt arms.
        pred_sq = np.asarray(rec["arms"]["honest"]["pred_sq_dists"], dtype=np.float64)
        true_sq = np.asarray(rec["true_sq_dists"], dtype=np.float64)
        j212_res = j212.evaluate_seed_arrays(seed, pred_sq, true_sq)
        j212_results.append(j212_res)

    distinct_final = len({r["planner"]["final_fingerprint"] for r in seed_records}) == len(SEEDS)
    distinct_avg = len({r["planner"]["averaged_fingerprint"] for r in seed_records}) == len(SEEDS)
    structural_ok = bool(
        distinct_final
        and distinct_avg
        and all(s["passed"] for s in per_seed_structural)
    )

    useful_ok = bool(structural_ok and all(r["gates"]["useful_pass"] for r in j212_results))
    stronger_ok = bool(structural_ok and all(r["gates"]["stronger_pass"] for r in j212_results))
    strict_zero_wrong_stops = bool(
        all(r["diagnostics"]["wrong_stop_rows"] == 0 for r in j212_results)
    )

    return {
        "distinct_final_fingerprints": bool(distinct_final),
        "distinct_averaged_fingerprints": bool(distinct_avg),
        "structural_per_seed": per_seed_structural,
        "structural_pass": structural_ok,
        "j212_seeds": j212_results,
        "useful_pass": useful_ok,
        "stronger_pass": stronger_ok,
        "strict_zero_wrong_stops": strict_zero_wrong_stops,
    }


def evaluate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Replay and verify a saved fresh-stops.json payload."""
    if payload.get("experiment") != EXPERIMENT_NAME:
        raise ValueError(f"unexpected experiment name: {payload.get('experiment')!r}")
    if payload.get("config") != protocol_config():
        raise ValueError("config mismatch")
    seed_records = payload.get("seed_records")
    if not isinstance(seed_records, list):
        raise ValueError("missing seed_records")
    computed = evaluate_seed_records(seed_records)
    if "summary" in payload and payload["summary"] != computed:
        raise ValueError("inconsistent summary in payload")
    return computed


def render_markdown(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    lines = [
        f"# {EXPERIMENT_NAME}",
        "",
        "Prospective replication of the frozen J212 local stopping policy on freshly trained "
        "J204 worlds (seeds 232, 233, 234). J204 word restoration is upstream; the read budget "
        "below counts only J212 follow-up bits.",
        "",
        f"- Structural gates & distinct frozen fits: **{'PASS' if s['structural_pass'] else 'FAIL'}**",
        f"- Useful stopping (each seed >=98% solved, >=10% skip, <=1pp loss vs always-two, >=3pp gain vs uniform): "
        f"**{'PASS' if s['useful_pass'] else 'FAIL'}**",
        f"- Stronger (also >=2pp extra skip vs cheap, <=1pp loss vs cheap each seed): "
        f"**{'PASS' if s['stronger_pass'] else 'FAIL'}**",
        f"- Strict zero wrong stops: **{'YES' if s['strict_zero_wrong_stops'] else 'NO'}**",
        "",
        "| Seed | Src | Dir | Struct | Primary | Always stop | Always two | Cheap | Uniform (exp) | "
        "Skip (prim/cheap) | Q/sit | Wrong stops (p/r) | Extra fail vs 2 | "
        "Gain/Loss vs cheap | Useful | Stronger |",
        "|---:|---:|---:|:---:|---------|-------------|------------|-------|---------------|"
        "-------------------|-------|-------------------|-----------------|"
        "--------------------|:---:|:---:|",
    ]
    for st, sr in zip(s["structural_per_seed"], s["j212_seeds"], strict=True):
        seed = sr["seed"]
        src = SOURCE_SEED_MAP[seed]
        direction = "+1" if seed % 2 == 0 else "-1"
        r = sr["rates"]
        sk = sr["skipped_second_reads"]
        d = sr["diagnostics"]
        q_sit = sr["questions_per_situation"]["primary"]
        st_lbl = "PASS" if st["passed"] else "FAIL"
        u_lbl = "PASS" if sr["gates"]["useful_pass"] else "FAIL"
        s_lbl = "PASS" if sr["gates"]["stronger_pass"] else "FAIL"
        lines.append(
            f"| {seed} | {src} | `{direction}` | {st_lbl} | "
            f"{r['primary']*100:.2f}% ({sr['counts']['primary']}) | "
            f"{r['always_stop']*100:.2f}% ({sr['counts']['always_stop']}) | "
            f"{r['always_two']*100:.2f}% ({sr['counts']['always_two']}) | "
            f"{r['cheap']*100:.2f}% ({sr['counts']['cheap']}) | "
            f"{r['uniform']*100:.2f}% ({sr['counts']['uniform_expected']:.2f}) | "
            f"{sk['primary']}/{sk['cheap']} | {q_sit:.3f} | "
            f"{d['wrong_stop_pairs']}/{d['wrong_stop_rows']} | "
            f"{d['extra_failures_vs_always_two']} | "
            f"+{d['paired_gains_vs_cheap']}/-{d['paired_losses_vs_cheap']} | "
            f"{u_lbl} | {s_lbl} |"
        )
    lines.extend([
        "",
        "## Scope & Limitations",
        "",
        "- Separate independently trained planners in the same family; no pooled repeats.",
        "- Scores ONLY J204 `honest` predicted squared distances; corrupt arms are never used in the stopping policy.",
        "- J204 word restoration is upstream; budget counts only J212 follow-up bits.",
        "- Trusted yes/no answers, supplied 2:2 partitions, and simulator L2 <= 0.10 exact committed plan (including equivalents).",
        "- No general language or learned stopping policy claim.",
        "",
    ])
    return "\n".join(lines)


def run(output_dir: Path) -> dict[str, Any]:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_records = []
    for seed in SEEDS:
        rec = j204.run_seed(seed, spec=FRESH_SEED_SPECS[seed])
        seed_records.append(rec)

    summary = evaluate_seed_records(seed_records)
    payload = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "seed_records": seed_records,
        "summary": summary,
    }

    (out_dir / "fresh-stops.json").write_text(
        json.dumps(payload, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    (out_dir / "fresh-stops.md").write_text(render_markdown(payload), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="J213 fresh-stops prospective replication")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    payload = run(args.output_dir)
    s = payload["summary"]
    print(
        f"{EXPERIMENT_NAME}: structural={s['structural_pass']} "
        f"useful={s['useful_pass']} stronger={s['stronger_pass']} "
        f"strict_zero_wrong_stops={s['strict_zero_wrong_stops']}"
    )
    for sr in s["j212_seeds"]:
        r = sr["rates"]
        sk = sr["skipped_second_reads"]
        d = sr["diagnostics"]
        print(
            f"  seed {sr['seed']}: primary={r['primary']*100:.2f}% "
            f"always_stop={r['always_stop']*100:.2f}% "
            f"always_two={r['always_two']*100:.2f}% "
            f"cheap={r['cheap']*100:.2f}% "
            f"uniform={r['uniform']*100:.2f}% "
            f"skip={sk['primary']}/512 cheap_skip={sk['cheap']}/512 "
            f"wrong_stops={d['wrong_stop_pairs']}p/{d['wrong_stop_rows']}r "
            f"useful={sr['gates']['useful_pass']} stronger={sr['gates']['stronger_pass']}"
        )


if __name__ == "__main__":
    main()
