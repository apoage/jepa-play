"""J168: does changing the order of the same words reverse J167 wording-4 errors?

Frozen text JEPA mechanism diagnostic on the selected development slice where
all J167 paired errors occurred: level 2 wording 4, seeds 0 and 1 (K=4, length 72).

For each scene in J167 wording 4 (260 scenes per seed incl. both surface orders,
520 questions per seed), we compare three variants using independent cosine
similarity against the two sorted candidate object vectors (ties -> -1 / wrong):
  - baseline: original wording 4 ("{a_on} is the {a}, {b_on} is the {b}. {q}")
  - rewritten: text-only clause rewrite ("the {a} is {a_on}, the {b} is {b_on}. {q}")
    keeping exact question, punctuation, raw & encoded token multisets, and object order
  - control: reverse order of the two original clauses ("{b_on} is the {b}, {a_on} is the {a}. {q}"),
    preserving meaning (matches the opposite J167 surface row)

Diagnostic on a reused subset selected after seeing failures. The explicit
text rewrite provides syntax. No claim of a learned fix or generalization.
CPU-only frozen inference. No absolute paths, vectors, or secrets in outputs.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import chain_reader as cr
from experiments import opposite_queries as oq
from experiments import tiny_core as j08
from jepa_play import core
from jepa_play.cards.ladder import ON

SEEDS = (0, 1)
WORDING_ID = 4
ARM = "infonce"
CHUNK_SIZE = 256

PASS_MIN_REWRITTEN_ACC = 0.90
PASS_MIN_MARGIN = 0.50

RESULT_JSON = ROOT / "notes" / "results" / "clause-order.json"
RESULT_MD = ROOT / "notes" / "results" / "clause-order.md"
J167_JSON = ROOT / "notes" / "results" / "opposite-queries.json"

_ON_PHRASES = tuple(ON[d] for d in ("left", "right", "top", "bottom"))


def _split_scene_and_question(text):
    """Split '<clause1>, <clause2>. <question>' into (clauses, question_suffix)."""
    dot_idx = text.find(". ")
    if dot_idx == -1:
        raise ValueError(f"Expected '. ' separating scene from question, got {text!r}")
    scene = text[:dot_idx]
    suffix = text[dot_idx + 2:]
    clauses = scene.split(", ")
    if len(clauses) != 2:
        raise ValueError(f"Expected exactly 2 comma-separated clauses, got {clauses!r}")
    return clauses, suffix


def _rewrite_clause(clause):
    """Text-only rewrite: '{on} is the {obj}' -> 'the {obj} is {on}'."""
    for on_phrase in _ON_PHRASES:
        prefix = f"{on_phrase} is the "
        if clause.startswith(prefix):
            obj = clause[len(prefix):]
            if not obj or " " in obj:
                raise ValueError(f"Unexpected object token in clause {clause!r}")
            return f"the {obj} is {on_phrase}", obj
    raise ValueError(f"Clause does not match any ladder ON phrase: {clause!r}")


def rewrite_wording4_question(text):
    """Rewrite both position-first clauses in wording 4 while preserving question and object order."""
    clauses, suffix = _split_scene_and_question(text)
    rw_clauses = []
    objects = []
    for c in clauses:
        rc, obj = _rewrite_clause(c)
        rw_clauses.append(rc)
        objects.append(obj)
    rewritten = f"{rw_clauses[0]}, {rw_clauses[1]}. {suffix}"
    return rewritten, objects, suffix


def reverse_wording4_clauses(text):
    """Control: reverse order of the two original clauses only, preserving question and meaning."""
    clauses, suffix = _split_scene_and_question(text)
    return f"{clauses[1]}, {clauses[0]}. {suffix}"


def _raw_tokens(text):
    return re.findall(r"[a-z]+|[^a-z\s]", text)


def _indep_choice(scores_q):
    """Independent argmax cosine in float64 from float32 scores; exact tie -> -1."""
    s0, s1 = float(scores_q[0]), float(scores_q[1])
    if s0 > s1:
        return 0
    if s1 > s0:
        return 1
    return -1


def _run_chunked(params, config, numbers, chunk_size=CHUNK_SIZE):
    out = []
    calls = 0
    for start in range(0, len(numbers), chunk_size):
        chunk = numbers[start:start + chunk_size]
        out.append(cr.run_frozen_core(params, config, chunk))
        calls += 1
    return np.concatenate(out, axis=0) if out else np.zeros((0, 768), dtype=np.float32), calls


def _cosine_batch_float32(preds, cand_vecs):
    """Compute [N, 2] float32 cosine similarities between preds [N, D] and cand_vecs [N, 2, D]."""
    import jax.numpy as jnp

    p = jnp.asarray(preds, dtype=jnp.float32)
    c = jnp.asarray(cand_vecs, dtype=jnp.float32)
    p_n = jnp.maximum(jnp.linalg.norm(p, axis=-1, keepdims=True), 1e-12)
    c_n = jnp.maximum(jnp.linalg.norm(c, axis=-1, keepdims=True), 1e-12)
    s = jnp.einsum("nd,ncd->nc", p / p_n, c / c_n)
    return np.asarray(s, dtype=np.float32)


def summarize_records(records):
    """Compute float64 accuracy, both-correct scenes, ties, and paired wins/losses."""
    variants = ("baseline", "rewritten", "control")
    n_scenes = len(records)
    n_q = 2 * n_scenes

    res = {"n_scenes": n_scenes, "n_questions": n_q, "variants": {}, "paired_rewritten_minus": {}}
    q_ok = {}

    for v in variants:
        ok_list = []
        both_ok = 0
        ties_q = 0
        for r in records:
            g0, g1 = r["gold"]
            c0, c1 = r["choices"][v]
            o0 = c0 == g0
            o1 = c1 == g1
            ok_list.extend([o0, o1])
            if o0 and o1:
                both_ok += 1
            if c0 == -1:
                ties_q += 1
            if c1 == -1:
                ties_q += 1
        arr = np.array(ok_list, dtype=np.bool_)
        q_ok[v] = arr
        correct_q = int(arr.sum())
        res["variants"][v] = {
            "correct_questions": correct_q,
            "total_questions": n_q,
            "question_acc": float(np.float64(correct_q) / np.float64(n_q)) if n_q else 0.0,
            "both_correct_scenes": int(both_ok),
            "both_correct_rate": float(np.float64(both_ok) / np.float64(n_scenes)) if n_scenes else 0.0,
            "tie_questions": int(ties_q),
        }

    rw = q_ok["rewritten"]
    for ctrl in ("baseline", "control"):
        c = q_ok[ctrl]
        wins = int((rw & ~c).sum())
        losses = int((~rw & c).sum())
        res["paired_rewritten_minus"][ctrl] = {
            "wins": wins,
            "losses": losses,
            "net": wins - losses,
            "delta_acc": float(res["variants"]["rewritten"]["question_acc"] - res["variants"][ctrl]["question_acc"]),
        }
    return res


def check_gate(seed_results, j167_match_ok, invariants_ok):
    """Evaluate J168 pass gate strictly from computed summaries and checks."""
    leakage_ok = all(
        s["leakage"]["held_pairs_in_l2_train"] == 0
        and s["leakage"]["train_text_matches_baseline"] == 0
        and s["leakage"]["train_text_matches_rewritten"] == 0
        and s["leakage"]["train_text_matches_control"] == 0
        and s["leakage"]["truncated_tokens"] == 0
        for s in seed_results
    )
    rw_ge_90_each_seed = all(
        s["summary"]["variants"]["rewritten"]["question_acc"] >= PASS_MIN_REWRITTEN_ACC
        for s in seed_results
    )
    margin_ge_50pp_baseline_each_seed = all(
        (
            s["summary"]["variants"]["rewritten"]["question_acc"]
            - s["summary"]["variants"]["baseline"]["question_acc"]
        ) >= PASS_MIN_MARGIN
        for s in seed_results
    )
    margin_ge_50pp_control_each_seed = all(
        (
            s["summary"]["variants"]["rewritten"]["question_acc"]
            - s["summary"]["variants"]["control"]["question_acc"]
        ) >= PASS_MIN_MARGIN
        for s in seed_results
    )
    return {
        "j167_coverage_and_baseline_match": bool(j167_match_ok),
        "invariants_ok": bool(invariants_ok),
        "leakage_and_truncation_ok": bool(leakage_ok),
        "rewritten_ge_90_each_seed": bool(rw_ge_90_each_seed),
        "margin_ge_50pp_over_baseline_each_seed": bool(margin_ge_50pp_baseline_each_seed),
        "margin_ge_50pp_over_control_each_seed": bool(margin_ge_50pp_control_each_seed),
        "passed": bool(
            j167_match_ok
            and invariants_ok
            and leakage_ok
            and rw_ge_90_each_seed
            and margin_ge_50pp_baseline_each_seed
            and margin_ge_50pp_control_each_seed
        ),
    }


def _load_j167_wording4_map(j167_path):
    """Scorer-only loader: map (seed, a, b, axis, surface_order) -> J167 independent choices."""
    data = json.loads(Path(j167_path).read_text())
    mapping = {}
    for s in data["seeds"]:
        if s["seed"] not in SEEDS:
            continue
        for r in s["records"]:
            if r["wording"] == WORDING_ID:
                key = (r["seed"], r["pair"][0], r["pair"][1], r["axis"], r["surface_order"])
                mapping[key] = list(r["choices"]["independent"])
    return mapping


def evaluate_seed(seed, data_root, checkpoint_root, chunk_size=CHUNK_SIZE):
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

    train_l2_texts = {
        q for c in cards if c["level"] == 2 and c["split"] == "train" for q in c["questions"]
    }
    train_texts = [table["texts"][i] for i in np.flatnonzero(table["train"])]
    vocabulary = core.make_vocabulary(train_texts)
    config = j08.config_of(ARM)
    empty_params = core.start(config, jax.random.key(0))[0]
    ckpt_path = Path(checkpoint_root) / "tiny_core" / f"{ARM}_seed{seed}.eqx"
    params = eqx.tree_deserialise_leaves(ckpt_path, empty_params)

    all_scenes, base_leakage = oq.extract_dataset(cards, seed)
    scenes = [s for s in all_scenes if s["wording"] == WORDING_ID]
    scene_by_key = {
        (s["pair"][0], s["pair"][1], s["axis"], s["surface_order"]): s for s in scenes
    }

    base_texts = []
    rw_texts = []
    ctrl_texts = []
    raw_multiset_mismatches = 0
    control_surface_mismatches = 0
    question_or_object_mismatches = 0

    for s in scenes:
        opp = scene_by_key[(s["pair"][0], s["pair"][1], s["axis"], 1 - s["surface_order"])]
        for q_idx, q_key in enumerate(("q0", "q1")):
            b_txt = s[q_key]
            r_txt, r_objs, r_suffix = rewrite_wording4_question(b_txt)
            c_txt = reverse_wording4_clauses(b_txt)

            # Check raw token multiset equality
            if Counter(_raw_tokens(b_txt)) != Counter(_raw_tokens(r_txt)):
                raw_multiset_mismatches += 1
            # Check exact question/suffix preserved and object order preserved
            _, b_suffix = _split_scene_and_question(b_txt)
            if r_suffix != b_suffix:
                question_or_object_mismatches += 1
            if r_objs != [b_txt.split(". ")[0].split(", ")[0].split(" is the ")[1],
                          b_txt.split(". ")[0].split(", ")[1].split(" is the ")[1]]:
                question_or_object_mismatches += 1
            # Check control matches opposite J167 surface row exactly
            if c_txt != opp[q_key]:
                control_surface_mismatches += 1

            base_texts.append(b_txt)
            rw_texts.append(r_txt)
            ctrl_texts.append(c_txt)

    all_texts = base_texts + rw_texts + ctrl_texts
    numbers, unk_count, trunc_count = cr.encode_and_check(all_texts, vocabulary, max_length=j08.FULL_LENGTH)
    n_q = len(base_texts)
    base_nums = numbers[:n_q]
    rw_nums = numbers[n_q:2 * n_q]
    ctrl_nums = numbers[2 * n_q:]

    enc_multiset_mismatches = 0
    for i in range(n_q):
        if Counter(int(x) for x in base_nums[i]) != Counter(int(x) for x in rw_nums[i]):
            enc_multiset_mismatches += 1

    preds, num_calls = _run_chunked(params, config, numbers, chunk_size=chunk_size)
    cand_idx_list = []
    for s in scenes:
        c0 = answer_index[s["candidates"][0]]
        c1 = answer_index[s["candidates"][1]]
        cand_idx_list.append([c0, c1])  # q0
        cand_idx_list.append([c0, c1])  # q1
    cand_idx = np.array(cand_idx_list, dtype=np.int32)
    cand_vecs = centered_vectors[cand_idx]

    s_base = _cosine_batch_float32(preds[:n_q], cand_vecs)
    s_rw = _cosine_batch_float32(preds[n_q:2 * n_q], cand_vecs)
    s_ctrl = _cosine_batch_float32(preds[2 * n_q:], cand_vecs)

    records = []
    for i, s in enumerate(scenes):
        j0, j1 = 2 * i, 2 * i + 1
        sb = [[float(s_base[j0, 0]), float(s_base[j0, 1])], [float(s_base[j1, 0]), float(s_base[j1, 1])]]
        sr = [[float(s_rw[j0, 0]), float(s_rw[j0, 1])], [float(s_rw[j1, 0]), float(s_rw[j1, 1])]]
        sc = [[float(s_ctrl[j0, 0]), float(s_ctrl[j0, 1])], [float(s_ctrl[j1, 0]), float(s_ctrl[j1, 1])]]
        records.append({
            "seed": s["seed"],
            "pair": s["pair"],
            "wording": WORDING_ID,
            "surface_order": s["surface_order"],
            "axis": s["axis"],
            "gold": s["gold"],
            "scores": {"baseline": sb, "rewritten": sr, "control": sc},
            "choices": {
                "baseline": [_indep_choice(sb[0]), _indep_choice(sb[1])],
                "rewritten": [_indep_choice(sr[0]), _indep_choice(sr[1])],
                "control": [_indep_choice(sc[0]), _indep_choice(sc[1])],
            },
        })

    by_axis = {}
    for ax in sorted({r["axis"] for r in records}):
        by_axis[ax] = summarize_records([r for r in records if r["axis"] == ax])

    by_surface = {}
    for so in sorted({r["surface_order"] for r in records}):
        by_surface[str(so)] = summarize_records([r for r in records if r["surface_order"] == so])

    leakage = {
        "distinct_held_facts": base_leakage["distinct_held_facts"],
        "held_pairs_in_l2_train": base_leakage["held_pairs_in_l2_train"],
        "train_text_matches_baseline": sum(1 for t in base_texts if t in train_l2_texts),
        "train_text_matches_rewritten": sum(1 for t in rw_texts if t in train_l2_texts),
        "train_text_matches_control": sum(1 for t in ctrl_texts if t in train_l2_texts),
        "unknown_tokens": int(unk_count),
        "truncated_tokens": int(trunc_count),
    }
    invariants = {
        "raw_multiset_mismatches": int(raw_multiset_mismatches),
        "encoded_multiset_mismatches": int(enc_multiset_mismatches),
        "question_or_object_mismatches": int(question_or_object_mismatches),
        "control_surface_mismatches": int(control_surface_mismatches),
    }

    return {
        "seed": int(seed),
        "core_calls": int(num_calls),
        "leakage": leakage,
        "invariants": invariants,
        "summary": summarize_records(records),
        "by_axis": by_axis,
        "by_surface": by_surface,
        "records": records,
    }


def write_markdown(report, path):
    lines = [
        "# J168: Clause-Order Intervention on J167 Wording 4",
        "",
        f"- **Verdict**: `{'PASS' if report['gate']['passed'] else 'FAIL'}`",
        f"- **Model**: J08 `{ARM}`, seeds `{list(SEEDS)}`, K=4, length 72 (CPU-only frozen inference)",
        f"- **Subset**: level 2 wording `{WORDING_ID}` (reused development slice selected after seeing J167 failures)",
        f"- **Chunk size**: `{report['config']['chunk_size']}`",
        f"- **Total core calls**: `{report['total_core_calls']}`",
        f"- **Total scenes / questions**: `{report['pooled']['n_scenes']}` scenes / `{report['pooled']['n_questions']}` questions (3 variants encoded per question)",
        "",
        "## Gate checks",
        "",
    ]
    for k, v in report["gate"].items():
        lines.append(f"- `{k}`: `{v}`")

    lines += [
        "",
        "## Pooled results (independent cosine, ties wrong)",
        "",
        "| Variant | Correct / Total | Question Acc | Both-correct Scenes | Ties (q) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for v, st in report["pooled"]["variants"].items():
        lines.append(
            f"| `{v}` | {st['correct_questions']} / {st['total_questions']} | "
            f"{st['question_acc']:.4%} | {st['both_correct_scenes']} / {report['pooled']['n_scenes']} "
            f"({st['both_correct_rate']:.4%}) | {st['tie_questions']} |"
        )

    lines += [
        "",
        "## Paired comparison (rewritten minus control, question level)",
        "",
        "| Comparator | Wins | Losses | Net | Delta Acc |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for ctrl, st in report["pooled"]["paired_rewritten_minus"].items():
        lines.append(
            f"| `{ctrl}` | {st['wins']} | {st['losses']} | {st['net']:+d} | {st['delta_acc']:+.4%} |"
        )

    lines += [
        "",
        "## Per seed",
        "",
        "| Seed | Scenes | OOV | Trunc | Calls | Baseline | Rewritten | Control | RW vs Base (W/L) | RW vs Ctrl (W/L) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in report["seeds"]:
        lk = s["leakage"]
        vs = s["summary"]["variants"]
        pm = s["summary"]["paired_rewritten_minus"]
        lines.append(
            f"| {s['seed']} | {s['summary']['n_scenes']} | {lk['unknown_tokens']} | {lk['truncated_tokens']} | "
            f"{s['core_calls']} | {vs['baseline']['question_acc']:.4%} | {vs['rewritten']['question_acc']:.4%} | "
            f"{vs['control']['question_acc']:.4%} | {pm['baseline']['wins']}/{pm['baseline']['losses']} | "
            f"{pm['control']['wins']}/{pm['control']['losses']} |"
        )

    lines += [
        "",
        "## By axis (pooled across seeds 0, 1)",
        "",
        "| Axis | Scenes | Baseline | Rewritten | Control |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for ax, sm in report["by_axis"].items():
        vs = sm["variants"]
        lines.append(
            f"| `{ax}` | {sm['n_scenes']} | {vs['baseline']['question_acc']:.4%} | "
            f"{vs['rewritten']['question_acc']:.4%} | {vs['control']['question_acc']:.4%} |"
        )

    lines += [
        "",
        "## By surface order (pooled across seeds 0, 1)",
        "",
        "| Surface Order | Scenes | Baseline | Rewritten | Control |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for so, sm in report["by_surface"].items():
        vs = sm["variants"]
        lines.append(
            f"| `{so}` | {sm['n_scenes']} | {vs['baseline']['question_acc']:.4%} | "
            f"{vs['rewritten']['question_acc']:.4%} | {vs['control']['question_acc']:.4%} |"
        )

    lines += [
        "",
        "## Limits",
        "",
        "- Diagnostic on a reused subset (wording 4, seeds 0 and 1) selected after seeing J167 failures.",
        "- The explicit text rewrite provides syntax; this is not a claim of a learned fix or generalization.",
        "- No recipe, gold, side labels, order, or old scores are used as prediction inputs.",
        "",
    ]
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="J168 clause-order intervention on J167 wording 4")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    args = parser.parse_args()

    seed_results = []
    all_records = []
    for seed in SEEDS:
        sr = evaluate_seed(seed, args.data_root, args.checkpoint_root, chunk_size=args.chunk_size)
        seed_results.append(sr)
        all_records.extend(sr["records"])

    # Scorer-only comparison against J167 saved baseline independent choices
    j167_map = _load_j167_wording4_map(J167_JSON)
    j167_match_ok = len(all_records) == len(j167_map)
    if j167_match_ok:
        for r in all_records:
            key = (r["seed"], r["pair"][0], r["pair"][1], r["axis"], r["surface_order"])
            if key not in j167_map or r["choices"]["baseline"] != j167_map[key]:
                j167_match_ok = False
                break

    invariants_ok = all(
        all(v == 0 for v in s["invariants"].values()) for s in seed_results
    )

    pooled = summarize_records(all_records)
    by_axis = {
        ax: summarize_records([r for r in all_records if r["axis"] == ax])
        for ax in sorted({r["axis"] for r in all_records})
    }
    by_surface = {
        str(so): summarize_records([r for r in all_records if r["surface_order"] == so])
        for so in sorted({r["surface_order"] for r in all_records})
    }
    gate = check_gate(seed_results, j167_match_ok, invariants_ok)

    report = {
        "experiment": "J168-clause-order",
        "config": {
            "arm": ARM,
            "thinking": 4,
            "seeds": list(SEEDS),
            "wording": WORDING_ID,
            "length": j08.FULL_LENGTH,
            "chunk_size": int(args.chunk_size),
            "precision": "float32_similarities_scored_in_float64",
        },
        "total_core_calls": sum(s["core_calls"] for s in seed_results),
        "gate": gate,
        "pooled": pooled,
        "by_axis": by_axis,
        "by_surface": by_surface,
        "seeds": seed_results,
    }

    RESULT_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULT_JSON.write_text(json.dumps(report, separators=(",", ":")) + "\n")
    write_markdown(report, RESULT_MD)

    rw_acc = pooled["variants"]["rewritten"]["question_acc"]
    b_acc = pooled["variants"]["baseline"]["question_acc"]
    c_acc = pooled["variants"]["control"]["question_acc"]
    print(
        f"J168 done: passed={gate['passed']} rewritten={rw_acc:.4%} "
        f"baseline={b_acc:.4%} control={c_acc:.4%} "
        f"scenes={pooled['n_scenes']} calls={report['total_core_calls']}"
    )


if __name__ == "__main__":
    main()
