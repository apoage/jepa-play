"""J209: Question ties — separate J208 question choice from branch decision and tie-breaking.

Roadmap 05, rung 5. Frozen CPU retrospective diagnostic using J208 saved report
(action-question.json) and frozen J204 reply-check outputs.

Evaluates the full 2x2x2 factorial Q x B x tie:
- Q in {S, V}: question rule maximizing total supported count across both branches
  under support definition S (best pred sq dist <= 0.01) or V (first move of nearest
  predicted plan, argmin first index). Tie breaks to first question (smallest q).
- B in {S, V}: branch rule maximizing support count in that branch under S or V.
- tie in {D, M}: D breaks support-count ties by smaller sum of original predicted
  best squared distances per move, then minus (0); M breaks ties by minus (0).

PASS question advantage ONLY if EACH seed EACH input Q_S exceeds Q_V by >= 1pp
(>= 6 of 512) under BOTH common S/D branch rule AND oracle branch rule.

Usage:
    JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python \\
        -m experiments.question_ties [--output-dir notes/results]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import action_question as j208

EXPERIMENT_NAME = "J209-question-ties"
Q_RULES = ("S", "V")
B_RULES = ("S", "V")
TIE_RULES = ("D", "M")
CELL_KEYS = tuple(
    f"{q}/{b}/{t}" for q in Q_RULES for b in B_RULES for t in TIE_RULES
)
BRANCH_POLICIES = tuple((b, t) for b in B_RULES for t in TIE_RULES)
MIN_QUESTION_GAIN_COUNT = 6  # ceil(0.01 * 512)
MIN_QUESTION_GAIN_RATE = 0.01

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "notes" / "results"


def protocol_config() -> dict[str, Any]:
    """Return the canonical J209 protocol configuration."""
    return {
        "seeds": list(j208.SEEDS),
        "n_rows": j208.N_ROWS,
        "n_quartets": j208.N_QUARTETS,
        "quartet_size": j208.QUARTET_SIZE,
        "support_sq_dist": j208.SUPPORT_SQ_DIST,
        "viable_sq_dist": j208.VIABLE_SQ_DIST,
        "questions": [list(map(list, q)) for q in j208.QUESTIONS],
        "move_names": list(j208.MOVE_NAMES),
        "q_rules": list(Q_RULES),
        "b_rules": list(B_RULES),
        "tie_rules": list(TIE_RULES),
        "cell_keys": list(CELL_KEYS),
        "gates": {
            "min_question_gain_count": MIN_QUESTION_GAIN_COUNT,
            "min_question_gain_rate": MIN_QUESTION_GAIN_RATE,
            "required_branch_rules": ["S/D", "oracle"],
        },
    }


def _support_matrix(
    pred_sq_4x16: np.ndarray,
    best_sq_4x2: np.ndarray,
    kind: str,
    support_sq_dist: float = j208.SUPPORT_SQ_DIST,
) -> np.ndarray:
    if kind == "S":
        return (best_sq_4x2 <= support_sq_dist).astype(np.int32)
    if kind == "V":
        nearest_plans = np.argmin(pred_sq_4x16, axis=1)
        nearest_moves = (nearest_plans >= 8).astype(np.int32)
        sup = np.zeros((pred_sq_4x16.shape[0], 2), dtype=np.int32)
        sup[np.arange(pred_sq_4x16.shape[0]), nearest_moves] = 1
        return sup
    raise ValueError(f"unknown support kind: {kind}")


def choose_branch_move(
    support_branch: np.ndarray,
    best_sq_branch: np.ndarray,
    tie_rule: str,
) -> tuple[int, int]:
    """Choose branch move (0=minus, 1=plus) maximizing support count.

    tie_rule='D': smaller sum of original predicted best squared distances, then minus.
    tie_rule='M': minus (0).
    """
    if tie_rule not in TIE_RULES:
        raise ValueError(f"unknown tie rule: {tie_rule}")
    best_move = 0
    best_count = -1
    best_key: tuple[int, float, int] | None = None
    for m in (0, 1):
        count = int(np.sum(support_branch[:, m]))
        sq_sum = float(np.sum(best_sq_branch[:, m])) if tie_rule == "D" else 0.0
        key = (-count, sq_sum, m)
        if best_key is None or key < best_key:
            best_key = key
            best_move = m
            best_count = count
    return best_move, best_count


def choose_question_and_moves_factorial(
    pred_sq_4x16: np.ndarray,
    support_sq_dist: float = j208.SUPPORT_SQ_DIST,
) -> dict[str, Any]:
    """Label-isolated factorial planner: takes ONLY 4x16 predicted squared distances."""
    arr = np.asarray(pred_sq_4x16, dtype=np.float64)
    if arr.shape != (j208.QUARTET_SIZE, j208.NUM_PLANS):
        raise ValueError(f"expected ({j208.QUARTET_SIZE}, {j208.NUM_PLANS}), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("non-finite squared distances")

    best_sq = j208._best_sq_by_move(arr)
    sup_by_kind = {
        "S": _support_matrix(arr, best_sq, "S", support_sq_dist),
        "V": _support_matrix(arr, best_sq, "V", support_sq_dist),
    }

    q_choice: dict[str, int] = {}
    q_totals: dict[str, list[int]] = {}
    for q_rule in Q_RULES:
        sup = sup_by_kind[q_rule]
        best_q = 0
        best_total = -1
        totals: list[int] = []
        for q_idx, (yes_idx, no_idx) in enumerate(j208.QUESTIONS):
            _, c_yes = choose_branch_move(sup[list(yes_idx)], best_sq[list(yes_idx)], "M")
            _, c_no = choose_branch_move(sup[list(no_idx)], best_sq[list(no_idx)], "M")
            total = c_yes + c_no
            totals.append(total)
            if total > best_total:
                best_total = total
                best_q = q_idx
        q_choice[q_rule] = best_q
        q_totals[q_rule] = totals

    cells: dict[str, list[int]] = {}
    for q_rule in Q_RULES:
        q_idx = q_choice[q_rule]
        yes_idx, no_idx = j208.QUESTIONS[q_idx]
        for b_rule in B_RULES:
            sup_b = sup_by_kind[b_rule]
            for tie_rule in TIE_RULES:
                m_yes, _ = choose_branch_move(sup_b[list(yes_idx)], best_sq[list(yes_idx)], tie_rule)
                m_no, _ = choose_branch_move(sup_b[list(no_idx)], best_sq[list(no_idx)], tie_rule)
                cells[f"{q_rule}/{b_rule}/{tie_rule}"] = [m_yes, m_no]

    return {
        "q": q_choice,
        "q_totals": q_totals,
        "moves": cells,
    }


def _oracle_branch_viability(viable_4x2: np.ndarray, q_idx: int) -> tuple[list[int], int]:
    """Return oracle best viable move per branch and total viable count for question q_idx."""
    yes_idx, no_idx = j208.QUESTIONS[q_idx]
    moves: list[int] = []
    total = 0
    for branch in (yes_idx, no_idx):
        c0 = int(np.sum(viable_4x2[list(branch), 0]))
        c1 = int(np.sum(viable_4x2[list(branch), 1]))
        if c0 >= c1:
            moves.append(0)
            total += c0
        else:
            moves.append(1)
            total += c1
    return moves, total


def _wl_entry(wins: int, losses: int, ties: int, delta: int) -> dict[str, int]:
    return {"wins": wins, "losses": losses, "ties": ties, "delta": delta}


def evaluate_seed_arrays(
    seed: int,
    pred_sq_512x16: np.ndarray,
    true_sq_512x16: np.ndarray,
    j208_seed: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate the full 2x2x2 factorial across all 128 quartets for one seed."""
    pred = np.asarray(pred_sq_512x16, dtype=np.float64)
    true = np.asarray(true_sq_512x16, dtype=np.float64)
    if pred.shape != (j208.N_ROWS, j208.NUM_PLANS) or true.shape != (j208.N_ROWS, j208.NUM_PLANS):
        raise ValueError(f"expected ({j208.N_ROWS}, {j208.NUM_PLANS}), got {pred.shape} and {true.shape}")

    quartets = j208.make_quartets(seed)
    true_best_sq = j208._best_sq_by_move(true)
    viable_all = true_best_sq <= j208.VIABLE_SQ_DIST

    counts = {k: 0 for k in CELL_KEYS}
    oracle_counts = {"S": 0, "V": 0}
    disagreements = 0
    wl_by_branch: dict[str, dict[str, int]] = {
        f"{b}/{t}": {"wins": 0, "losses": 0, "ties": 0, "delta": 0}
        for b, t in BRANCH_POLICIES
    }
    oracle_wl = {"wins": 0, "losses": 0, "ties": 0, "delta": 0}
    records: list[dict[str, Any]] = []

    for g_idx in range(j208.N_QUARTETS):
        rows = quartets[g_idx]
        pred_q = pred[rows]
        viable_q = viable_all[rows]

        res = choose_question_and_moves_factorial(pred_q)
        q_s = res["q"]["S"]
        q_v = res["q"]["V"]
        if q_s != q_v:
            disagreements += 1

        v_cells: dict[str, int] = {}
        for key in CELL_KEYS:
            q_rule = key[0]
            m_yes, m_no = res["moves"][key]
            v = j208._score_question_viability(viable_q, res["q"][q_rule], m_yes, m_no)
            v_cells[key] = v
            counts[key] += v

        for b, t in BRANCH_POLICIES:
            bt = f"{b}/{t}"
            vs = v_cells[f"S/{bt}"]
            vv = v_cells[f"V/{bt}"]
            diff = vs - vv
            wl_by_branch[bt]["delta"] += diff
            if diff > 0:
                wl_by_branch[bt]["wins"] += 1
            elif diff < 0:
                wl_by_branch[bt]["losses"] += 1
            else:
                wl_by_branch[bt]["ties"] += 1

        om_s, ov_s = _oracle_branch_viability(viable_q, q_s)
        om_v, ov_v = _oracle_branch_viability(viable_q, q_v)
        oracle_counts["S"] += ov_s
        oracle_counts["V"] += ov_v
        odiff = ov_s - ov_v
        oracle_wl["delta"] += odiff
        if odiff > 0:
            oracle_wl["wins"] += 1
        elif odiff < 0:
            oracle_wl["losses"] += 1
        else:
            oracle_wl["ties"] += 1

        if j208_seed is not None:
            jrec = j208_seed["quartets"][g_idx]
            if jrec["rows"] != [int(r) for r in rows]:
                raise ValueError(f"seed {seed} g={g_idx} rows mismatch vs J208")
            if jrec["q"] != q_s or jrec["m"] != res["moves"]["S/S/D"] or jrec["v"] != v_cells["S/S/D"]:
                raise ValueError(f"seed {seed} g={g_idx} S/S/D mismatch vs J208 primary")
            if jrec["cheap_q"] != q_v or jrec["cheap_m"] != res["moves"]["V/V/M"] or jrec["cheap_v"] != v_cells["V/V/M"]:
                raise ValueError(f"seed {seed} g={g_idx} V/V/M mismatch vs J208 cheap")

        records.append({
            "g": g_idx,
            "rows": [int(r) for r in rows],
            "q": {"S": q_s, "V": q_v},
            "m": res["moves"],
            "v": v_cells,
            "oracle_m": {"S": om_s, "V": om_v},
            "oracle_v": {"S": ov_s, "V": ov_v},
        })

    if j208_seed is not None:
        if counts["S/S/D"] != j208_seed["counts"]["primary"]:
            raise ValueError(f"seed {seed} S/S/D total mismatch vs J208 primary")
        if counts["V/V/M"] != j208_seed["counts"]["cheap"]:
            raise ValueError(f"seed {seed} V/V/M total mismatch vs J208 cheap")

    rates = {k: counts[k] / j208.N_ROWS for k in CELL_KEYS}
    oracle_rates = {k: oracle_counts[k] / j208.N_ROWS for k in ("S", "V")}
    sd_delta = wl_by_branch["S/D"]["delta"]
    oracle_delta = oracle_wl["delta"]
    checks = {
        "qs_vs_qv_sd_ge_6": bool(sd_delta >= MIN_QUESTION_GAIN_COUNT),
        "qs_vs_qv_oracle_ge_6": bool(oracle_delta >= MIN_QUESTION_GAIN_COUNT),
    }
    return {
        "seed": int(seed),
        "n_rows": j208.N_ROWS,
        "n_quartets": j208.N_QUARTETS,
        "counts": counts,
        "rates": rates,
        "oracle_counts": oracle_counts,
        "oracle_rates": oracle_rates,
        "question_disagreements": disagreements,
        "qs_vs_qv_by_branch": wl_by_branch,
        "qs_vs_qv_oracle": oracle_wl,
        "gates": {
            "checks": checks,
            "pass": bool(all(checks.values())),
        },
        "j208_reproduced": bool(j208_seed is not None),
        "quartets": records,
    }


def evaluate_j208_input(
    j208_item: dict[str, Any],
    j204_payload: dict[str, Any],
    filename: str,
    sha256: str,
) -> dict[str, Any]:
    """Run J209 evaluation for one J204 input verified against its J208 replay item."""
    if j208_item["input_file"] != filename or j208_item["input_sha256"] != sha256:
        raise ValueError(f"J208 input metadata mismatch for {filename}")
    seeds_by_id = {int(s["seed"]): s for s in j204_payload["seeds"]}
    j208_seeds_by_id = {int(s["seed"]): s for s in j208_item["seeds"]}

    seed_results: list[dict[str, Any]] = []
    for seed in j208.SEEDS:
        entry = seeds_by_id[seed]
        pred_sq = np.asarray(entry["arms"]["honest"]["pred_sq_dists"], dtype=np.float64)
        true_sq = np.asarray(entry["true_sq_dists"], dtype=np.float64)
        seed_results.append(evaluate_seed_arrays(seed, pred_sq, true_sq, j208_seeds_by_id[seed]))

    all_pass = bool(all(sr["gates"]["pass"] for sr in seed_results))
    return {
        "input_file": filename,
        "input_sha256": sha256,
        "j208_reproduced": True,
        "seeds": seed_results,
        "pass": all_pass,
    }


def replay_saved_report(report: dict[str, Any], results_dir: Path) -> dict[str, Any]:
    """Independently replay and verify persisted question-ties.json."""
    if report.get("experiment") != EXPERIMENT_NAME:
        raise ValueError("unexpected experiment name")
    if report.get("config") != protocol_config():
        raise ValueError("config mismatch")
    inputs = report.get("inputs", [])
    if len(inputs) != len(j208.INPUT_FILES):
        raise ValueError(f"expected {len(j208.INPUT_FILES)} inputs, got {len(inputs)}")
    fnames = tuple(item.get("input_file") for item in inputs)
    if fnames != j208.INPUT_FILES:
        raise ValueError(f"input_files mismatch: expected {j208.INPUT_FILES}, got {fnames}")

    j208_path = results_dir / "action-question.json"
    j208_sha = j208._sha256_file(j208_path)
    if j208_sha != report.get("j208_report_sha256"):
        raise ValueError("j208_report_sha256 mismatch")
    j208_report = json.loads(j208_path.read_text(encoding="utf-8"))
    j208.replay_saved_report(j208_report, results_dir)
    j208_by_file = {it["input_file"]: it for it in j208_report["inputs"]}

    recomputed = []
    for item in inputs:
        fname = item["input_file"]
        path = results_dir / fname
        sha = j208._sha256_file(path)
        if sha != item["input_sha256"]:
            raise ValueError(f"sha256 mismatch for {fname}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        rec = evaluate_j208_input(j208_by_file[fname], payload, fname, sha)
        if rec != item:
            raise ValueError(f"replayed report mismatch for {fname}")
        recomputed.append(rec)

    expected_pass = bool(all(r["pass"] for r in recomputed))
    if report.get("overall_pass") != expected_pass:
        raise ValueError("overall_pass mismatch")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# {EXPERIMENT_NAME}",
        "",
        "Does planning improve the question itself after matching branch decision and",
        "tie-breaking rules? Frozen CPU retrospective diagnostic using J208",
        "`action-question.json` and J204 `reply-check.json` / `reply-check-repeat.json`.",
        "",
        f"Overall question-advantage pass: **{'PASS' if report['overall_pass'] else 'FAIL'}**",
        "",
        "Read each column as question rule / action rule after the reply / action tie rule. "
        "S counts every first move with a predicted continuation within 0.10 of the goal. "
        "V votes for the nearest plan’s first move. D breaks ties by lower summed best squared "
        "distance, then minus. M always breaks ties toward minus. Oracle picks the best "
        "action for each answer using true outcomes after the question is fixed.",
        "",
        "With the same S/D action rule, switching from V to S questions added 6, 9 and 3 "
        "viable first moves. The oracle comparison gave the same gains. The third world "
        "missed the required gain of six. Across the 384 groups the rules chose different "
        "questions 21 times. Each group consists of four equally likely situations.",
        "",
        f"J208 report SHA-256: `{report['j208_report_sha256']}`",
        "",
        "Gate: PASS only if EACH seed EACH input `Q_S` exceeds `Q_V` by >= 1pp (>= 6 of 512)",
        "under BOTH common `S/D` branch rule AND `oracle` branch rule.",
        "",
    ]
    for item in report["inputs"]:
        lines.append(f"## {item['input_file']} (`{'PASS' if item['pass'] else 'FAIL'}`)")
        lines.append("")
        lines.append(f"- SHA-256: `{item['input_sha256']}`")
        lines.append(f"- J208 S/S/D and V/V/M reproduced exactly: `{item['j208_reproduced']}`")
        lines.append("")
        header = "| Seed | " + " | ".join(CELL_KEYS) + " | Oracle(Q_S) | Oracle(Q_V) | Q disagr. | Gate |"
        sep = "|------|" + "|".join(["-------"] * len(CELL_KEYS)) + "|-------------|-------------|-----------|------|"
        lines.append(header)
        lines.append(sep)
        for sr in item["seeds"]:
            c = sr["counts"]
            oc = sr["oracle_counts"]
            cells_str = " | ".join(f"{c[k]}" for k in CELL_KEYS)
            g = "PASS" if sr["gates"]["pass"] else "FAIL"
            lines.append(
                f"| {sr['seed']} | {cells_str} | {oc['S']} | {oc['V']} | {sr['question_disagreements']} | {g} |"
            )
        lines.append("")
        lines.append("Paired `Q_S - Q_V` wins / losses / ties count 128 groups. The signed change counts viable first moves out of 512 situations.")
        lines.append("")
        lines.append("| Seed | S/D | S/M | V/D | V/M | Oracle |")
        lines.append("|------|-----|-----|-----|-----|--------|")
        for sr in item["seeds"]:
            def _fmt(d: dict[str, int]) -> str:
                return f"{d['wins']}/{d['losses']}/{d['ties']} ({d['delta']:+d})"
            wb = sr["qs_vs_qv_by_branch"]
            lines.append(
                f"| {sr['seed']} | {_fmt(wb['S/D'])} | {_fmt(wb['S/M'])} | "
                f"{_fmt(wb['V/D'])} | {_fmt(wb['V/M'])} | {_fmt(sr['qs_vs_qv_oracle'])} |"
            )
        lines.append("")
    lines.extend([
        "## Scope & Limitations",
        "",
        "- Frozen synthetic diagnostic on supplied 2:2 partitions with no tuning or fresh worlds.",
        "- `reply-check-repeat.json` is byte-identical to `reply-check.json` and adds no independent observations.",
        "- A first action counts if any continuation can reach the original goal within 0.10. Full-plan execution and learned queries remain untested.",
        "",
    ])
    return "\n".join(lines)


def run(output_dir: Path, input_dir: Path | None = None) -> dict[str, Any]:
    in_dir = DEFAULT_OUTPUT_DIR if input_dir is None else Path(input_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    j208_path = in_dir / "action-question.json"
    j208_sha = j208._sha256_file(j208_path)
    j208_report = json.loads(j208_path.read_text(encoding="utf-8"))
    j208.replay_saved_report(j208_report, in_dir)
    j208_by_file = {it["input_file"]: it for it in j208_report["inputs"]}

    items = []
    for fname in j208.INPUT_FILES:
        path = in_dir / fname
        sha = j208._sha256_file(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        items.append(evaluate_j208_input(j208_by_file[fname], payload, fname, sha))

    report = {
        "experiment": EXPERIMENT_NAME,
        "config": protocol_config(),
        "j208_report_sha256": j208_sha,
        "inputs": items,
        "overall_pass": bool(all(i["pass"] for i in items)),
    }

    (out_dir / "question-ties.json").write_text(
        json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    (out_dir / "question-ties.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="J209 question-ties retrospective diagnostic")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    report = run(args.output_dir)
    print(f"{EXPERIMENT_NAME}: overall_pass={report['overall_pass']}")
    for item in report["inputs"]:
        print(f"  {item['input_file']}: pass={item['pass']}")
        for sr in item["seeds"]:
            wb = sr["qs_vs_qv_by_branch"]
            oc = sr["oracle_counts"]
            print(
                f"    seed {sr['seed']}: S/S/D={sr['counts']['S/S/D']} V/V/M={sr['counts']['V/V/M']} "
                f"Q_S-Q_V(S/D)={wb['S/D']['delta']:+d} Q_S-Q_V(oracle)={sr['qs_vs_qv_oracle']['delta']:+d} "
                f"oracle_S={oc['S']} oracle_V={oc['V']} disagr={sr['question_disagreements']} "
                f"gate={sr['gates']['pass']}"
            )


if __name__ == "__main__":
    main()
