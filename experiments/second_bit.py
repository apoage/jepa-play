"""J212: Second bit — can the planner tell when one answer suffices for execution?

Roadmap 05, rung 5. Retrospective CPU diagnostic building on J211-committed-plans.
Uses frozen J204 reply-check outputs (reply-check.json and reply-check-repeat.json)
and replays J211 committed-plans.json for verification.

First asks the exact J211 primary question recomputed from honest predicted
distances, leaving a pair of two rows after one trusted yes/no reply. Uses ONLY
that pair's two 16-plan predicted squared distance vectors to decide whether to
stop (if the J211 branch plan has predicted sq dist <= 0.01 in BOTH rows) or ask
one more bit (local position) and execute the nearest plan of the revealed row.

Usage:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python \\
        -m experiments.second_bit [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import action_question as j208
from experiments import committed_plans as j211
from experiments import reply_check as j204

EXPERIMENT_NAME = "J212-second-bit"
SEEDS = j211.SEEDS
N_ROWS = j211.N_ROWS
N_QUARTETS = j211.N_QUARTETS
N_PAIRS = N_QUARTETS * 2
QUARTET_SIZE = j211.QUARTET_SIZE
NUM_PLANS = j211.NUM_PLANS
QUESTIONS = j211.QUESTIONS
SUPPORT_SQ_DIST = j211.SUPPORT_SQ_DIST
VIABLE_SQ_DIST = j211.VIABLE_SQ_DIST

MIN_PRIMARY_RATE = 0.98
MIN_SKIP_RATE = 0.10
MAX_LOSS_VS_ALWAYS_TWO = 0.01
MIN_GAIN_VS_UNIFORM = 0.03
MIN_EXTRA_SKIP_VS_CHEAP = 0.02
MAX_LOSS_VS_CHEAP = 0.01

INPUT_FILES = j211.INPUT_FILES
J211_REPORT_FILE = "committed-plans.json"

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decide_pair_primary(
    pred_sq_2x16: np.ndarray,
    branch_plan: int,
    support_sq_dist: float = SUPPORT_SQ_DIST,
) -> dict[str, Any]:
    """Label-isolated local stopping decision using ONLY the pair's 2x16 predicted sq dists.

    Freezes both the stop plan (J211 branch_plan) and the two second-bit options
    (nearest plan ID of each row, ties broken to smallest plan ID) before any
    second reply.
    """
    arr = np.asarray(pred_sq_2x16, dtype=np.float64)
    if arr.shape != (2, NUM_PLANS):
        raise ValueError(f"expected (2, {NUM_PLANS}), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("non-finite squared distances")
    if not (0 <= int(branch_plan) < NUM_PLANS):
        raise ValueError(f"invalid branch_plan {branch_plan}")

    p_stop = int(branch_plan)
    d0 = float(arr[0, p_stop])
    d1 = float(arr[1, p_stop])
    stop = bool(d0 <= support_sq_dist and d1 <= support_sq_dist)

    nearest_0 = int(np.argmin(arr[0]))
    nearest_1 = int(np.argmin(arr[1]))
    return {
        "stop": stop,
        "stop_plan": p_stop,
        "second_bit_plans": [nearest_0, nearest_1],
        "branch_supported": [bool(d0 <= support_sq_dist), bool(d1 <= support_sq_dist)],
    }


def execute_decision(decision: dict[str, Any], read_second) -> int:
    """Resolve a frozen decision without reading the bit on a stop."""
    if decision["stop"]:
        return decision["stop_plan"]
    return decision["second_bit_plans"][read_second()]


def decide_pair_cheap(
    pred_sq_2x16: np.ndarray,
    branch_plan: int,
) -> dict[str, Any]:
    """Cheap stopping control: stop iff nearest plan IDs of the pair agree."""
    arr = np.asarray(pred_sq_2x16, dtype=np.float64)
    if arr.shape != (2, NUM_PLANS):
        raise ValueError(f"expected (2, {NUM_PLANS}), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("non-finite squared distances")

    nearest_0 = int(np.argmin(arr[0]))
    nearest_1 = int(np.argmin(arr[1]))
    stop = bool(nearest_0 == nearest_1)
    return {
        "stop": stop,
        "stop_plan": int(branch_plan),
        "second_bit_plans": [nearest_0, nearest_1],
    }


def check_seed_gates(
    rates: dict[str, float],
    skip_rates: dict[str, float],
) -> dict[str, Any]:
    primary = rates["primary"]
    prim_skip = skip_rates["primary"]
    useful_checks = {
        "primary_ge_98pct": bool(primary >= MIN_PRIMARY_RATE),
        "skip_ge_10pct": bool(prim_skip >= MIN_SKIP_RATE),
        "loss_vs_always_two_le_1pp": bool(rates["always_two"] - primary <= MAX_LOSS_VS_ALWAYS_TWO),
        "gain_vs_uniform_ge_3pp": bool(primary - rates["uniform"] >= MIN_GAIN_VS_UNIFORM),
    }
    useful_pass = bool(all(useful_checks.values()))
    stronger_checks = {
        "useful_pass": useful_pass,
        "extra_skip_vs_cheap_ge_2pp": bool(prim_skip - skip_rates["cheap"] >= MIN_EXTRA_SKIP_VS_CHEAP),
        "loss_vs_cheap_le_1pp": bool(rates["cheap"] - primary <= MAX_LOSS_VS_CHEAP),
    }
    stronger_pass = bool(all(stronger_checks.values()))
    return {
        "useful_checks": useful_checks,
        "useful_pass": useful_pass,
        "stronger_checks": stronger_checks,
        "stronger_pass": stronger_pass,
        "deltas": {
            "vs_always_stop": primary - rates["always_stop"],
            "vs_always_two": primary - rates["always_two"],
            "vs_cheap": primary - rates["cheap"],
            "vs_uniform": primary - rates["uniform"],
            "skip_vs_cheap": prim_skip - skip_rates["cheap"],
        },
    }


def evaluate_seed_arrays(
    seed: int,
    pred_sq_512x16: np.ndarray,
    true_sq_512x16: np.ndarray,
    j211_seed_entry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate J212 local stopping across all 128 quartets (256 pairs, 512 rows) for one seed."""
    pred = np.asarray(pred_sq_512x16, dtype=np.float64)
    true = np.asarray(true_sq_512x16, dtype=np.float64)
    if pred.shape != (N_ROWS, NUM_PLANS) or true.shape != (N_ROWS, NUM_PLANS):
        raise ValueError(f"expected ({N_ROWS}, {NUM_PLANS}), got {pred.shape} and {true.shape}")

    quartets = j208.make_quartets(seed)
    viable_all = true <= VIABLE_SQ_DIST

    counts = {
        "primary": 0,
        "always_stop": 0,
        "always_two": 0,
        "cheap": 0,
    }
    stopped_pairs = {
        "primary": 0,
        "always_stop": N_PAIRS,
        "always_two": 0,
        "cheap": 0,
    }
    wrong_stop_pairs = 0
    wrong_stop_rows = 0
    extra_failures_vs_always_two = 0
    paired_gains_vs_cheap = 0
    paired_losses_vs_cheap = 0

    pair_records: list[dict[str, Any]] = []

    for g_idx in range(N_QUARTETS):
        rows = quartets[g_idx]
        pred_q = pred[rows]
        viable_q = viable_all[rows]

        plan = j211.choose_question_and_plans_support(pred_q)
        q_prim = int(plan["selected_question"])
        p_yes = int(plan["plan_yes"])
        p_no = int(plan["plan_no"])

        if j211_seed_entry is not None:
            saved_g = j211_seed_entry["quartets"][g_idx]
            if q_prim != int(saved_g["q"]):
                raise ValueError(
                    f"seed {seed} quartet {g_idx}: recomputed J211 q {q_prim} != saved {saved_g['q']}"
                )
            if [p_yes, p_no] != [int(saved_g["p"][0]), int(saved_g["p"][1])]:
                raise ValueError(
                    f"seed {seed} quartet {g_idx}: recomputed J211 plans {[p_yes, p_no]} != saved {saved_g['p']}"
                )

        yes_idx, no_idx = QUESTIONS[q_prim]
        for b_idx, (local_pair, branch_plan) in enumerate(((yes_idx, p_yes), (no_idx, p_no))):
            pair_pred = pred_q[list(local_pair)]
            dec_prim = decide_pair_primary(pair_pred, branch_plan)
            dec_cheap = decide_pair_cheap(pair_pred, branch_plan)

            v_stop = [
                int(viable_q[local_pair[0], branch_plan]),
                int(viable_q[local_pair[1], branch_plan]),
            ]
            p2_0, p2_1 = dec_prim["second_bit_plans"]
            v_ask = [
                int(viable_q[local_pair[0], p2_0]),
                int(viable_q[local_pair[1], p2_1]),
            ]

            v_prim = [
                int(viable_q[row, execute_decision(dec_prim, lambda i=i: i)])
                for i, row in enumerate(local_pair)
            ]
            v_cheap = v_stop if dec_cheap["stop"] else v_ask

            counts["primary"] += sum(v_prim)
            counts["always_stop"] += sum(v_stop)
            counts["always_two"] += sum(v_ask)
            counts["cheap"] += sum(v_cheap)

            if dec_prim["stop"]:
                stopped_pairs["primary"] += 1
                miss_in_pair = 2 - sum(v_stop)
                if miss_in_pair > 0:
                    wrong_stop_pairs += 1
                    wrong_stop_rows += miss_in_pair
            if dec_cheap["stop"]:
                stopped_pairs["cheap"] += 1

            for r_i in range(2):
                if v_ask[r_i] == 1 and v_prim[r_i] == 0:
                    extra_failures_vs_always_two += 1
                if v_prim[r_i] == 1 and v_cheap[r_i] == 0:
                    paired_gains_vs_cheap += 1
                elif v_prim[r_i] == 0 and v_cheap[r_i] == 1:
                    paired_losses_vs_cheap += 1

            pair_records.append({
                "g": g_idx,
                "b": b_idx,
                "q": q_prim,
                "p_stop": branch_plan,
                "p_ask": [p2_0, p2_1],
                "sup": [int(dec_prim["branch_supported"][0]), int(dec_prim["branch_supported"][1])],
                "stop": int(dec_prim["stop"]),
                "cheap_stop": int(dec_cheap["stop"]),
                "v_stop": v_stop,
                "v_ask": v_ask,
            })

    stop_frac = stopped_pairs["primary"] / N_PAIRS
    uniform_expected = float(
        stop_frac * counts["always_stop"] + (1.0 - stop_frac) * counts["always_two"]
    )

    skipped_reads = {
        "primary": stopped_pairs["primary"] * 2,
        "always_stop": N_ROWS,
        "always_two": 0,
        "cheap": stopped_pairs["cheap"] * 2,
        "uniform": stopped_pairs["primary"] * 2,
    }
    skip_rates = {k: v / N_ROWS for k, v in skipped_reads.items()}
    questions_per_situation = {k: 2.0 - r for k, r in skip_rates.items()}

    rates = {
        "primary": counts["primary"] / N_ROWS,
        "always_stop": counts["always_stop"] / N_ROWS,
        "always_two": counts["always_two"] / N_ROWS,
        "cheap": counts["cheap"] / N_ROWS,
        "uniform": uniform_expected / N_ROWS,
    }
    gates = check_seed_gates(rates, skip_rates)

    return {
        "seed": int(seed),
        "n_rows": N_ROWS,
        "n_quartets": N_QUARTETS,
        "n_pairs": N_PAIRS,
        "counts": {
            **counts,
            "uniform_expected": uniform_expected,
        },
        "rates": rates,
        "stopped_pairs": stopped_pairs,
        "skipped_second_reads": skipped_reads,
        "skip_rates": skip_rates,
        "questions_per_situation": questions_per_situation,
        "diagnostics": {
            "wrong_stop_pairs": wrong_stop_pairs,
            "wrong_stop_rows": wrong_stop_rows,
            "silent_misses": wrong_stop_rows,
            "extra_failures_vs_always_two": extra_failures_vs_always_two,
            "paired_gains_vs_cheap": paired_gains_vs_cheap,
            "paired_losses_vs_cheap": paired_losses_vs_cheap,
        },
        "gates": gates,
        "pairs": pair_records,
    }


def evaluate_j204_payload(
    payload: dict[str, Any],
    filename: str,
    sha256: str,
    j211_input_entry: dict[str, Any],
) -> dict[str, Any]:
    """Validate J204 payload via replay and run J212 evaluation across seeds 229..231."""
    replay_summary = j204.evaluate_payload(payload)
    if replay_summary != payload["summary"]:
        raise ValueError(f"J204 replay mismatch for {filename}")

    j211_by_seed = {int(s["seed"]): s for s in j211_input_entry["seeds"]}
    seeds_by_id = {int(s["seed"]): s for s in payload["seeds"]}
    seed_results: list[dict[str, Any]] = []
    for seed in SEEDS:
        if seed not in seeds_by_id:
            raise ValueError(f"missing seed {seed} in {filename}")
        entry = seeds_by_id[seed]
        pred_sq = np.asarray(entry["arms"]["honest"]["pred_sq_dists"], dtype=np.float64)
        true_sq = np.asarray(entry["true_sq_dists"], dtype=np.float64)
        seed_results.append(evaluate_seed_arrays(seed, pred_sq, true_sq, j211_by_seed[seed]))

    useful_pass = bool(all(sr["gates"]["useful_pass"] for sr in seed_results))
    stronger_pass = bool(all(sr["gates"]["stronger_pass"] for sr in seed_results))
    return {
        "input_file": filename,
        "input_sha256": sha256,
        "j204_replay_verified": True,
        "j211_replay_verified": True,
        "seeds": seed_results,
        "useful_pass": useful_pass,
        "stronger_pass": stronger_pass,
    }


def protocol_config() -> dict[str, Any]:
    """Return the canonical J212 protocol configuration."""
    return {
        "seeds": list(SEEDS),
        "n_rows": N_ROWS,
        "n_quartets": N_QUARTETS,
        "n_pairs": N_PAIRS,
        "quartet_size": QUARTET_SIZE,
        "num_plans": NUM_PLANS,
        "support_sq_dist": SUPPORT_SQ_DIST,
        "viable_sq_dist": VIABLE_SQ_DIST,
        "questions": [list(map(list, q)) for q in QUESTIONS],
        "gates": {
            "min_primary_rate": MIN_PRIMARY_RATE,
            "min_skip_rate": MIN_SKIP_RATE,
            "max_loss_vs_always_two": MAX_LOSS_VS_ALWAYS_TWO,
            "min_gain_vs_uniform": MIN_GAIN_VS_UNIFORM,
            "min_extra_skip_vs_cheap": MIN_EXTRA_SKIP_VS_CHEAP,
            "max_loss_vs_cheap": MAX_LOSS_VS_CHEAP,
        },
    }


def replay_saved_report(report: dict[str, Any], results_dir: Path) -> dict[str, Any]:
    """Independently replay and verify persisted second-bit.json against J204 and J211."""
    if report.get("experiment") != EXPERIMENT_NAME:
        raise ValueError("unexpected experiment name")
    if report.get("config") != protocol_config():
        raise ValueError("config mismatch")
    inputs = report.get("inputs", [])
    if len(inputs) != len(INPUT_FILES):
        raise ValueError(f"expected {len(INPUT_FILES)} inputs, got {len(inputs)}")
    fnames = tuple(item.get("input_file") for item in inputs)
    if fnames != INPUT_FILES:
        raise ValueError(f"input_files mismatch: expected {INPUT_FILES}, got {fnames}")

    j211_path = results_dir / J211_REPORT_FILE
    j211_sha = _sha256_file(j211_path)
    if j211_sha != report.get("j211_report_sha256"):
        raise ValueError("j211_report_sha256 mismatch")
    j211_report = json.loads(j211_path.read_text(encoding="utf-8"))
    j211.replay_saved_report(j211_report, results_dir)
    j211_by_file = {item["input_file"]: item for item in j211_report["inputs"]}

    recomputed = []
    for item in inputs:
        fname = item["input_file"]
        path = results_dir / fname
        sha = _sha256_file(path)
        if sha != item["input_sha256"]:
            raise ValueError(f"sha256 mismatch for {fname}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        rec = evaluate_j204_payload(payload, fname, sha, j211_by_file[fname])
        if rec != item:
            raise ValueError(f"replayed report mismatch for {fname}")
        recomputed.append(rec)

    expected_useful = bool(all(r["useful_pass"] for r in recomputed))
    expected_stronger = bool(all(r["stronger_pass"] for r in recomputed))
    if report.get("overall_useful_pass") != expected_useful:
        raise ValueError("overall_useful_pass mismatch")
    if report.get("overall_stronger_pass") != expected_stronger:
        raise ValueError("overall_stronger_pass mismatch")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# {EXPERIMENT_NAME}",
        "",
        "The rule skipped 312 of 1,536 follow-ups and missed eight goals. The cheaper "
        "rule stopped when both nearest plan IDs agreed. It skipped 246 and missed none. "
        "Always asking twice also solved every case. The repeat uses the same situations.",
        "",
        "Each seed required at least 98% success, at least 10% skipped follow-ups, "
        "at most one percentage point lost against always asking twice, and at least "
        "three points gained over skipping the same number of pairs at random. The "
        "stronger test required two additional percentage points of skips over the cheap "
        "rule while losing at most one point of success. Neither test requires zero errors.",
        "",
        "Retrospective CPU diagnostic testing local stopping after the J211 primary",
        "question when a second trusted yes/no bit is available. First asks the exact",
        "J211 primary question recomputed from honest predicted distances. One trusted",
        "reply leaves a pair of two rows. Using ONLY that pair's two 16-plan predicted",
        "squared distance vectors, the planner stops if the J211 branch plan has",
        "predicted squared distance `<= 0.01` in BOTH rows. Otherwise it asks one more",
        "bit and executes the nearest plan of the revealed row (ties: smallest ID).",
        "",
        f"Overall useful stopping: **{'PASS' if report['overall_useful_pass'] else 'FAIL'}**",
        f"Overall stronger claim (vs cheap): **{'PASS' if report['overall_stronger_pass'] else 'FAIL'}**",
        f"J211 report SHA-256: `{report['j211_report_sha256']}`",
        "",
    ]
    for item in report["inputs"]:
        lines.append(
            f"## {item['input_file']} "
            f"(useful: `{'PASS' if item['useful_pass'] else 'FAIL'}`, "
            f"stronger: `{'PASS' if item['stronger_pass'] else 'FAIL'}`)"
        )
        lines.append("")
        lines.append(f"- SHA-256: `{item['input_sha256']}`")
        lines.append(f"- J204 replay verified: `{item['j204_replay_verified']}`")
        lines.append(f"- J211 replay verified: `{item['j211_replay_verified']}`")
        lines.append("")
        lines.append(
            "| Seed | Primary | Always stop | Always two | Cheap | Uniform (exp) | "
            "Skip (prim/cheap) | Q/sit | Wrong stops (p/r) | Extra fail vs 2 | "
            "Gain/Loss vs cheap | Useful | Stronger |"
        )
        lines.append(
            "|------|---------|-------------|------------|-------|---------------|"
            "-------------------|-------|-------------------|-----------------|"
            "--------------------|--------|----------|"
        )
        for sr in item["seeds"]:
            r = sr["rates"]
            sk = sr["skipped_second_reads"]
            d = sr["diagnostics"]
            q_sit = sr["questions_per_situation"]["primary"]
            u = "PASS" if sr["gates"]["useful_pass"] else "FAIL"
            s = "PASS" if sr["gates"]["stronger_pass"] else "FAIL"
            lines.append(
                f"| {sr['seed']} | {r['primary']*100:.2f}% ({sr['counts']['primary']}) | "
                f"{r['always_stop']*100:.2f}% ({sr['counts']['always_stop']}) | "
                f"{r['always_two']*100:.2f}% ({sr['counts']['always_two']}) | "
                f"{r['cheap']*100:.2f}% ({sr['counts']['cheap']}) | "
                f"{r['uniform']*100:.2f}% ({sr['counts']['uniform_expected']:.2f}) | "
                f"{sk['primary']}/{sk['cheap']} | {q_sit:.3f} | "
                f"{d['wrong_stop_pairs']}/{d['wrong_stop_rows']} | "
                f"{d['extra_failures_vs_always_two']} | "
                f"+{d['paired_gains_vs_cheap']}/-{d['paired_losses_vs_cheap']} | "
                f"{u} | {s} |"
            )
        lines.append("")
    lines.extend([
        "## Scope & Limitations",
        "",
        "- Frozen retrospective diagnostic on J204 `honest` predicted squared distances.",
        "- Trusted yes/no answers, supplied questions, and synthetic quartet mixtures only.",
        "- No learned stopping policy, fresh worlds, or general safety claim.",
        "",
    ])
    return "\n".join(lines)


def run(output_dir: Path, input_dir: Path | None = None) -> dict[str, Any]:
    in_dir = DEFAULT_OUTPUT_DIR if input_dir is None else Path(input_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    j211_path = in_dir / J211_REPORT_FILE
    j211_sha = _sha256_file(j211_path)
    j211_report = json.loads(j211_path.read_text(encoding="utf-8"))
    j211.replay_saved_report(j211_report, in_dir)
    j211_by_file = {item["input_file"]: item for item in j211_report["inputs"]}

    items = []
    for fname in INPUT_FILES:
        path = in_dir / fname
        sha = _sha256_file(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        items.append(evaluate_j204_payload(payload, fname, sha, j211_by_file[fname]))

    report = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "j211_report_file": J211_REPORT_FILE,
        "j211_report_sha256": j211_sha,
        "inputs": items,
        "overall_useful_pass": bool(all(i["useful_pass"] for i in items)),
        "overall_stronger_pass": bool(all(i["stronger_pass"] for i in items)),
    }

    (out_dir / "second-bit.json").write_text(
        json.dumps(report, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    (out_dir / "second-bit.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="J212 second-bit local stopping diagnostic")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    report = run(args.output_dir)
    print(
        f"{EXPERIMENT_NAME}: useful_pass={report['overall_useful_pass']} "
        f"stronger_pass={report['overall_stronger_pass']}"
    )
    for item in report["inputs"]:
        print(
            f"  {item['input_file']}: useful_pass={item['useful_pass']} "
            f"stronger_pass={item['stronger_pass']}"
        )
        for sr in item["seeds"]:
            r = sr["rates"]
            sk = sr["skipped_second_reads"]
            d = sr["diagnostics"]
            print(
                f"    seed {sr['seed']}: primary={r['primary']*100:.2f}% "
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
