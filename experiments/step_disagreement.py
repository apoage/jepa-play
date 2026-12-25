"""J169: Can the frozen J08 reader flag its own mistakes via step disagreement?

Evaluates the frozen J08 InfoNCE text core (seeds 0, 1, 2; length 72) across
predictor steps K=(1, 2, 3, 4) in a single run per text on the full J167
development set (level 2 held-out pairs x held-out wordings, including wording 4).

Policy (sees ONLY the 4x2 float32 cosine scores for one question):
  - At each K in {1, 2, 3, 4}, pick argmax over the two sorted candidates (tie -> -1).
  - Flag if any K has a tie OR any of K=1,2,3 disagrees with K=4.
  - Otherwise accept K=4.

Offline controls:
  - always_accept: flags nothing (0 flagged).
  - matched_margin: flags the exact same count per seed as primary using the
    lowest absolute K=4 cosine margin (float64 diff of saved float32 scores;
    ties broken by original J167 record order, then q0 before q1).

Reused development set; no generalization claims. CPU-only frozen inference.
No vectors, absolute paths, or secrets in JSON outputs.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import chain_reader as cr
from experiments import opposite_queries as oq
from experiments import tiny_core as j08
from jepa_play import core

SEEDS = (0, 1, 2)
STEPS = (1, 2, 3, 4)
ARM = "infonce"
CHUNK_SIZE = 256
EXPECTED_TOTAL_QUESTIONS = 9336

PASS_MIN_ERROR_FLAG_RATE = 0.80
PASS_MIN_CORRECT_RETAIN_RATE = 0.90

RESULT_JSON = ROOT / "notes" / "results" / "step-disagreement.json"
RESULT_MD = ROOT / "notes" / "results" / "step-disagreement.md"


def decide_question_from_step_scores(step_scores):
    """Policy seeing ONLY one question's [4, 2] cosine scores for K=(1,2,3,4).

    No wording, labels, recipe, question index, syntax, seed, opposite query,
    or previous scores. Exact ties yield -1.
    Returns (choices_k1_to_k4, flagged).
    """
    s = np.asarray(step_scores, dtype=np.float64)
    if s.shape != (4, 2):
        raise ValueError(f"Expected (4, 2) step scores, got {s.shape}")

    choices = []
    for k in range(4):
        if s[k, 0] > s[k, 1]:
            choices.append(0)
        elif s[k, 1] > s[k, 0]:
            choices.append(1)
        else:
            choices.append(-1)

    c4 = choices[3]
    has_tie = any(c == -1 for c in choices)
    disagrees = any(c != c4 for c in choices[:3])
    return choices, bool(has_tie or disagrees)


def matched_margin_flags(k4_scores, target_count):
    """Offline matched-count control: flag lowest |s0 - s1| at K=4.

    Computed in float64 from saved float32 K4 scores.
    Ties broken by original J167 record order, then q0 before q1 (i.e. index).
    """
    n = len(k4_scores)
    if target_count <= 0:
        return [False] * n
    if target_count >= n:
        return [True] * n
    margins = np.abs(
        np.asarray(k4_scores, dtype=np.float64)[:, 0]
        - np.asarray(k4_scores, dtype=np.float64)[:, 1]
    )
    order = np.argsort(margins, kind="stable")
    flags = [False] * n
    for idx in order[:target_count]:
        flags[int(idx)] = True
    return flags


def _question_metrics(gold, k4_choices, flagged):
    n = len(gold)
    g = np.asarray(gold, dtype=np.int32)
    c4 = np.asarray(k4_choices, dtype=np.int32)
    fl = np.asarray(flagged, dtype=np.bool_)
    ok = c4 == g
    err = ~ok

    k4_correct = int(ok.sum())
    k4_errors = int(err.sum())
    errors_flagged = int((err & fl).sum())
    silent_errors = k4_errors - errors_flagged
    correct_flagged = int((ok & fl).sum())
    correct_retained = k4_correct - correct_flagged
    flagged_count = int(fl.sum())
    accepted_count = n - flagged_count

    return {
        "n_questions": n,
        "k4_correct": k4_correct,
        "k4_errors": k4_errors,
        "errors_flagged": errors_flagged,
        "silent_errors": silent_errors,
        "correct_flagged": correct_flagged,
        "correct_retained": correct_retained,
        "flagged_count": flagged_count,
        "accepted_count": accepted_count,
        "coverage": float(accepted_count / n) if n else None,
        "error_flag_rate": float(errors_flagged / k4_errors) if k4_errors else None,
        "correct_retain_rate": float(correct_retained / k4_correct) if k4_correct else None,
        "accepted_accuracy": float(correct_retained / accepted_count) if accepted_count else None,
    }


def summarize_records(records):
    """Compute K1..4 accuracies and flagging metrics for primary and controls."""
    n = len(records)
    gold = [r["gold"] for r in records]
    k4_choices = [r["choices"][3] for r in records]

    step_accs = {}
    for ki, k in enumerate(STEPS):
        corr = sum(1 for r in records if r["choices"][ki] == r["gold"])
        step_accs[str(k)] = {
            "correct": corr,
            "total": n,
            "acc": float(corr / n) if n else None,
        }

    primary_flags = [r["flagged"] for r in records]
    always_flags = [False] * n
    matched_flags = [r["matched_margin_flagged"] for r in records]

    return {
        "n_questions": n,
        "step_accuracies": step_accs,
        "methods": {
            "primary": _question_metrics(gold, k4_choices, primary_flags),
            "always_accept": _question_metrics(gold, k4_choices, always_flags),
            "matched_margin": _question_metrics(gold, k4_choices, matched_flags),
        },
    }


def check_gate(pooled_summary, seed_summaries, leakage_by_seed, parity_ok, total_questions):
    coverage_ok = total_questions == EXPECTED_TOTAL_QUESTIONS
    leakage_ok = all(
        lk["wordings_disjoint"]
        and lk["held_pairs_in_l2_train"] == 0
        and lk["train_text_matches"] == 0
        and lk["truncated_tokens"] == 0
        for lk in leakage_by_seed
    )

    p = pooled_summary["methods"]["primary"]
    m = pooled_summary["methods"]["matched_margin"]
    flag_ge_80 = (p["k4_errors"] > 0) and (p["errors_flagged"] / p["k4_errors"] >= PASS_MIN_ERROR_FLAG_RATE)
    retain_ge_90_each_seed = all(
        (s["methods"]["primary"]["k4_correct"] > 0)
        and (s["methods"]["primary"]["correct_retained"] / s["methods"]["primary"]["k4_correct"] >= PASS_MIN_CORRECT_RETAIN_RATE)
        for s in seed_summaries
    )
    beats_matched_margin = p["errors_flagged"] > m["errors_flagged"]

    return {
        "coverage_complete": coverage_ok,
        "parity_ok": bool(parity_ok),
        "leakage_ok": leakage_ok,
        "flag_ge_80pct_errors_pooled": flag_ge_80,
        "retain_ge_90pct_correct_each_seed": retain_ge_90_each_seed,
        "flag_gt_matched_margin_errors_pooled": beats_matched_margin,
        "passed": (
            coverage_ok
            and bool(parity_ok)
            and leakage_ok
            and flag_ge_80
            and retain_ge_90_each_seed
            and beats_matched_margin
        ),
    }


def _check_j167_parity(seed, scenes, q_records, j167_seed_map):
    if seed not in j167_seed_map:
        return False, f"seed {seed} missing in J167 reference"
    ref_records = j167_seed_map[seed]["records"]
    if len(ref_records) != len(scenes):
        return False, f"seed {seed} scene count mismatch: {len(scenes)} vs {len(ref_records)}"

    mismatches = 0
    for i, (s, ref) in enumerate(zip(scenes, ref_records)):
        if (
            s["pair"] != ref["pair"]
            or s["wording"] != ref["wording"]
            or s["surface_order"] != ref["surface_order"]
            or s["axis"] != ref["axis"]
            or s["gold"] != ref["gold"]
        ):
            mismatches += 1
            continue
        r0 = q_records[2 * i]
        r1 = q_records[2 * i + 1]
        if [r0["choices"][3], r1["choices"][3]] != ref["choices"]["independent"]:
            mismatches += 1
    return mismatches == 0, f"mismatches={mismatches}"


def evaluate_seed(seed, data_root, checkpoint_root, j167_seed_map, chunk_size=CHUNK_SIZE):
    import equinox as eqx
    import jax

    table = cr._load_j08_table(seed, data_root)
    cards = table["cards"]
    answers = table["answers"]
    answer_index = {a: i for i, a in enumerate(answers)}
    centered_vectors = (
        np.asarray(table["answer_vectors"], dtype=np.float32)
        - np.asarray(table["mean"], dtype=np.float32)
    )

    train_texts = [table["texts"][i] for i in np.flatnonzero(table["train"])]
    vocabulary = core.make_vocabulary(train_texts)
    config = j08.config_of(ARM)
    empty_params = core.start(config, jax.random.key(0))[0]
    ckpt_path = Path(checkpoint_root) / "tiny_core" / f"{ARM}_seed{seed}.eqx"
    params = eqx.tree_deserialise_leaves(ckpt_path, empty_params)
    model = core.with_parameters(config, params)

    scenes, leakage = oq.extract_dataset(cards, seed)
    q0_texts = [s["q0"] for s in scenes]
    q1_texts = [s["q1"] for s in scenes]
    all_texts = q0_texts + q1_texts

    numbers, unk_count, trunc_count = cr.encode_and_check(all_texts, vocabulary, max_length=j08.FULL_LENGTH)
    if trunc_count > 0:
        raise RuntimeError(f"Seed {seed}: encountered {trunc_count} truncated texts (max_length={j08.FULL_LENGTH})")

    leakage["unknown_tokens"] = int(unk_count)
    leakage["truncated_tokens"] = int(trunc_count)

    _, step_outputs = core.run_core(model, numbers, steps=STEPS, chunk=chunk_size)
    num_calls = (len(numbers) + chunk_size - 1) // chunk_size

    n = len(scenes)
    cand_idx = np.array(
        [[answer_index[s["candidates"][0]], answer_index[s["candidates"][1]]] for s in scenes],
        dtype=np.int32,
    )
    cand_vecs = centered_vectors[cand_idx]

    # scores_by_step: [4, n, 2, 2] float32
    scores_by_step = np.stack(
        [oq.cosine_2x2_float32(step_outputs[k][:n], step_outputs[k][n:], cand_vecs) for k in STEPS],
        axis=0,
    )

    records = []
    k4_scores_list = []
    for i, s in enumerate(scenes):
        for q_pos in (0, 1):
            step_sc = scores_by_step[:, i, q_pos, :]  # [4, 2] float32
            choices, flagged = decide_question_from_step_scores(step_sc)
            k4_scores_list.append(step_sc[3])
            records.append({
                "seed": int(seed),
                "scene_index": i,
                "q_index": q_pos,
                "pair": s["pair"],
                "wording": s["wording"],
                "surface_order": s["surface_order"],
                "axis": s["axis"],
                "gold": int(s["gold"][q_pos]),
                "scores": [[float(step_sc[k, 0]), float(step_sc[k, 1])] for k in range(4)],
                "choices": choices,
                "flagged": bool(flagged),
                "matched_margin_flagged": False,
            })

    target_flags = sum(1 for r in records if r["flagged"])
    mm_flags = matched_margin_flags(k4_scores_list, target_flags)
    for r, mf in zip(records, mm_flags):
        r["matched_margin_flagged"] = bool(mf)

    parity_ok, parity_detail = _check_j167_parity(seed, scenes, records, j167_seed_map)

    w4_records = [r for r in records if r["wording"] == 4]
    other_records = [r for r in records if r["wording"] != 4]

    return {
        "seed": int(seed),
        "core_calls": int(num_calls),
        "extra_score_evals": int(len(records) * (len(STEPS) - 1) * 2),
        "parity_ok": bool(parity_ok),
        "parity_detail": parity_detail,
        "leakage": leakage,
        "summary": summarize_records(records),
        "slices": {
            "wording_4": summarize_records(w4_records),
            "other_wordings": summarize_records(other_records),
        },
        "records": records,
    }


def write_markdown(report, path):
    p = report["pooled"]["methods"]["primary"]
    m = report["pooled"]["methods"]["matched_margin"]
    a = report["pooled"]["methods"]["always_accept"]

    def _fmt_pct(val):
        return "null" if val is None else f"{val:.4%}"

    lines = [
        "# J169: Step Disagreement on Frozen J08 Core",
        "",
        f"- **Verdict**: `{'PASS' if report['gate']['passed'] else 'FAIL'}`",
        f"- **Model**: J08 `{ARM}`, seeds `{list(SEEDS)}`, steps `{list(STEPS)}`, length 72 (CPU-only frozen inference)",
        f"- **Chunk size**: `{report['config']['chunk_size']}`",
        f"- **Total batched core calls**: `{report['total_core_calls']}` (1 run through 4 steps per text)",
        f"- **Readout overhead**: `{report['total_extra_score_evals']}` extra cosine score evaluations beyond K=4 (3 extra steps x 2 candidates x {report['pooled']['n_questions']} questions)",
        f"- **Total questions**: `{report['pooled']['n_questions']}`",
        "",
        "## Gate checks",
        "",
    ]
    for k, v in report["gate"].items():
        lines.append(f"- `{k}`: `{v}`")

    lines += [
        "",
        "## Pooled flagging results (K=4 base decisions)",
        "",
        "| Method | Flagged | Errors Flagged | Silent Errors | Correct Flagged | Correct Retained | Coverage | Accepted Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| `primary` (step disagreement) | {p['flagged_count']} | {p['errors_flagged']} / {p['k4_errors']} ({_fmt_pct(p['error_flag_rate'])}) | {p['silent_errors']} | {p['correct_flagged']} | {p['correct_retained']} / {p['k4_correct']} ({_fmt_pct(p['correct_retain_rate'])}) | {_fmt_pct(p['coverage'])} | {_fmt_pct(p['accepted_accuracy'])} |",
        f"| `matched_margin` (offline control) | {m['flagged_count']} | {m['errors_flagged']} / {m['k4_errors']} ({_fmt_pct(m['error_flag_rate'])}) | {m['silent_errors']} | {m['correct_flagged']} | {m['correct_retained']} / {m['k4_correct']} ({_fmt_pct(m['correct_retain_rate'])}) | {_fmt_pct(m['coverage'])} | {_fmt_pct(m['accepted_accuracy'])} |",
        f"| `always_accept` | {a['flagged_count']} | {a['errors_flagged']} / {a['k4_errors']} ({_fmt_pct(a['error_flag_rate'])}) | {a['silent_errors']} | {a['correct_flagged']} | {a['correct_retained']} / {a['k4_correct']} ({_fmt_pct(a['correct_retain_rate'])}) | {_fmt_pct(a['coverage'])} | {_fmt_pct(a['accepted_accuracy'])} |",
        "",
        "## K1..4 accuracies (by seed and pooled)",
        "",
        "| Split | K=1 | K=2 | K=3 | K=4 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for s in report["seeds"]:
        sa = s["summary"]["step_accuracies"]
        lines.append(
            f"| seed {s['seed']} | {sa['1']['correct']}/{sa['1']['total']} ({_fmt_pct(sa['1']['acc'])}) | "
            f"{sa['2']['correct']}/{sa['2']['total']} ({_fmt_pct(sa['2']['acc'])}) | "
            f"{sa['3']['correct']}/{sa['3']['total']} ({_fmt_pct(sa['3']['acc'])}) | "
            f"{sa['4']['correct']}/{sa['4']['total']} ({_fmt_pct(sa['4']['acc'])}) |"
        )
    psa = report["pooled"]["step_accuracies"]
    lines.append(
        f"| pooled | {psa['1']['correct']}/{psa['1']['total']} ({_fmt_pct(psa['1']['acc'])}) | "
        f"{psa['2']['correct']}/{psa['2']['total']} ({_fmt_pct(psa['2']['acc'])}) | "
        f"{psa['3']['correct']}/{psa['3']['total']} ({_fmt_pct(psa['3']['acc'])}) | "
        f"{psa['4']['correct']}/{psa['4']['total']} ({_fmt_pct(psa['4']['acc'])}) |"
    )

    lines += [
        "",
        "## Per seed primary vs matched margin",
        "",
        "| Seed | OOV | Trunc | Calls | Parity | Flagged | Primary Err Flag | Matched Err Flag | Primary Corr Retain | Coverage | Accepted Acc |",
        "| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in report["seeds"]:
        lk = s["leakage"]
        sp = s["summary"]["methods"]["primary"]
        sm = s["summary"]["methods"]["matched_margin"]
        lines.append(
            f"| {s['seed']} | {lk['unknown_tokens']} | {lk['truncated_tokens']} | {s['core_calls']} | "
            f"{s['parity_ok']} | {sp['flagged_count']} | {sp['errors_flagged']}/{sp['k4_errors']} | "
            f"{sm['errors_flagged']}/{sm['k4_errors']} | {sp['correct_retained']}/{sp['k4_correct']} ({_fmt_pct(sp['correct_retain_rate'])}) | "
            f"{_fmt_pct(sp['coverage'])} | {_fmt_pct(sp['accepted_accuracy'])} |"
        )

    lines += [
        "",
        "## Wording 4 vs other wordings (pooled, primary)",
        "",
        "| Slice | n | K4 Errors | Errors Flagged | Silent Errors | Correct Retained | Coverage | Accepted Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, key in (("wording 4", "wording_4"), ("other wordings", "other_wordings")):
        sl = report["pooled_slices"][key]["methods"]["primary"]
        lines.append(
            f"| {label} | {sl['n_questions']} | {sl['k4_errors']} | "
            f"{sl['errors_flagged']} ({_fmt_pct(sl['error_flag_rate'])}) | {sl['silent_errors']} | "
            f"{sl['correct_retained']}/{sl['k4_correct']} ({_fmt_pct(sl['correct_retain_rate'])}) | "
            f"{_fmt_pct(sl['coverage'])} | {_fmt_pct(sl['accepted_accuracy'])} |"
        )

    lines += [
        "",
        "## Limits",
        "",
        "- Reused J167 development set; no generalization claims.",
        "- `matched_margin` is an offline matched-count comparator only.",
        "- Policy sees only the 4x2 cosine scores for a single question.",
        "",
    ]
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="J169 step disagreement evaluation")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    args = parser.parse_args()

    j167_report = json.loads(oq.RESULT_JSON.read_text())
    j167_seed_map = {s["seed"]: s for s in j167_report["seeds"]}

    seed_results = []
    all_records = []
    for seed in SEEDS:
        sr = evaluate_seed(seed, args.data_root, args.checkpoint_root, j167_seed_map, chunk_size=args.chunk_size)
        seed_results.append(sr)
        all_records.extend(sr["records"])

    pooled = summarize_records(all_records)
    pooled_slices = {
        "wording_4": summarize_records([r for r in all_records if r["wording"] == 4]),
        "other_wordings": summarize_records([r for r in all_records if r["wording"] != 4]),
    }
    parity_ok = all(s["parity_ok"] for s in seed_results)
    gate = check_gate(
        pooled,
        [s["summary"] for s in seed_results],
        [s["leakage"] for s in seed_results],
        parity_ok=parity_ok,
        total_questions=len(all_records),
    )

    report = {
        "experiment": "J169-step-disagreement",
        "config": {
            "arm": ARM,
            "steps": list(STEPS),
            "seeds": list(SEEDS),
            "length": j08.FULL_LENGTH,
            "chunk_size": int(args.chunk_size),
            "precision": "float32_similarities_scored_in_float64",
        },
        "total_core_calls": sum(s["core_calls"] for s in seed_results),
        "total_extra_score_evals": sum(s["extra_score_evals"] for s in seed_results),
        "gate": gate,
        "pooled": pooled,
        "pooled_slices": pooled_slices,
        "seeds": seed_results,
    }

    RESULT_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULT_JSON.write_text(json.dumps(report, separators=(",", ":")) + "\n")
    write_markdown(report, RESULT_MD)

    p = pooled["methods"]["primary"]
    m = pooled["methods"]["matched_margin"]
    print(
        f"J169 done: passed={gate['passed']} "
        f"err_flagged={p['errors_flagged']}/{p['k4_errors']} "
        f"matched={m['errors_flagged']}/{m['k4_errors']} "
        f"corr_retained={p['correct_retained']}/{p['k4_correct']} "
        f"calls={report['total_core_calls']}"
    )


if __name__ == "__main__":
    main()
