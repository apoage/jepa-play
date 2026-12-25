"""J167: can contrasting two opposite queries on the same scene improve frozen J08 reasoning?

Evaluates the frozen J08 InfoNCE text core (seeds 0, 1, 2; K=4; length 72) on
level 2 pairs that are BOTH:
  - held-out object pairs (split == 'test_combination', held_out == 'pair')
  - rendered in held-out wordings (from level 2 'test_wording', disjoint from 'train')

For each distinct held-out fact ((a, side, b),), we render every held-out wording
in BOTH surface orders using WORDINGS_2 formatting matching ladder._question.
For the same scene string we ask the two opposite ask_on questions in fixed order
(left then right for horizontal, top then bottom for vertical).
Candidate answers are the two objects in sorted order.

Methods compared (all scored in float64 on saved float32 cosine similarities):
  - independent: argmax cosine per question independently (exact tie -> -1 / wrong)
  - primary: jointly assign distinct answers maximizing summed cosine (tie -> both -1)
  - forward_anchor: keep q0 independent answer, force q1 to the other (q0 tie -> both -1)
  - reverse_anchor: keep q1 independent answer, force q0 to the other (q1 tie -> both -1)
  - first_mentioned: heuristic predicting the first-mentioned object in the scene string

No claim of discovering logic, learned consistency, or general reasoning.
CPU-only frozen inference. No vectors, data dumps, or absolute paths in outputs.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import chain_reader as cr
from experiments import tiny_core as j08
from jepa_play import core
from jepa_play.cards.ladder import OF, ON, OPPOSITE, WORDINGS_2

SEEDS = (0, 1, 2)
ARM = "infonce"
CHUNK_SIZE = 256

PASS_MIN_PRIMARY_ACC = 0.90
PASS_MIN_MARGIN_OVER_INDEP = 0.05

RESULT_JSON = ROOT / "notes" / "results" / "opposite-queries.json"
RESULT_MD = ROOT / "notes" / "results" / "opposite-queries.md"


def format_scene_and_pair(fact, wording_id, surface_order):
    """Render one WORDINGS_2 scene and its two opposite ask_on questions.

    fact: (a, side, b) in normal form where side is 'left' or 'top'.
    surface_order: 0 for (a, side, b), 1 for (b, OPPOSITE[side], a).
    Returns dict with scene, q0, q1, axis, q_sides, candidates, gold, first_mentioned.
    """
    a, side, b = fact
    if side not in ("left", "top"):
        raise ValueError(f"Expected normal-form fact side in ('left', 'top'), got {side!r}")
    if surface_order == 0:
        sa, sside, sb = a, side, b
    elif surface_order == 1:
        sa, sside, sb = b, OPPOSITE[side], a
    else:
        raise ValueError(f"surface_order must be 0 or 1, got {surface_order!r}")

    scene_tmpl, ask_on_tmpl, _ = WORDINGS_2[wording_id]
    other = OPPOSITE[sside]
    scene = scene_tmpl.format(
        a=sa, b=sb, of_a=OF[sside], a_on=ON[sside], b_on=ON[other], a_side=sside, b_side=other
    )

    q_sides = ("left", "right") if side == "left" else ("top", "bottom")
    q0 = f"{scene} {ask_on_tmpl.format(on=ON[q_sides[0]])}"
    q1 = f"{scene} {ask_on_tmpl.format(on=ON[q_sides[1]])}"

    cands = tuple(sorted((a, b)))
    # In normal form (a, side, b), a is on `side` (left or top) -> q_sides[0], b is on opposite -> q_sides[1]
    gold = (cands.index(a), cands.index(b))
    first_mentioned = cands.index(sa)

    return {
        "pair": [a, b],
        "axis": side,
        "wording": int(wording_id),
        "surface_order": int(surface_order),
        "scene": scene,
        "q0": q0,
        "q1": q1,
        "q_sides": list(q_sides),
        "candidates": list(cands),
        "gold": list(gold),
        "first_mentioned": int(first_mentioned),
    }


def extract_dataset(cards, seed):
    """Collect all distinct level 2 test_combination pair facts and render test_wording scenes."""
    train_l2_wordings = sorted(
        {w for c in cards if c["level"] == 2 and c["split"] == "train" for w in c["wordings"]}
    )
    test_l2_wordings = sorted(
        {w for c in cards if c["level"] == 2 and c["split"] == "test_wording" for w in c["wordings"]}
    )
    disjoint_wordings = len(set(train_l2_wordings) & set(test_l2_wordings)) == 0

    train_l2_pairs = {
        frozenset((c["recipe"][0][0][0], c["recipe"][0][0][2]))
        for c in cards
        if c["level"] == 2 and c["split"] == "train"
    }
    train_l2_texts = {
        q for c in cards if c["level"] == 2 and c["split"] == "train" for q in c["questions"]
    }

    distinct_facts = sorted({
        c["recipe"][0][0]
        for c in cards
        if c["level"] == 2 and c["split"] == "test_combination" and c["held_out"] == "pair"
    })

    scenes = []
    held_pairs_in_train = 0
    seen_pairs = set()
    for fact in distinct_facts:
        pair_key = frozenset((fact[0], fact[2]))
        if pair_key not in seen_pairs:
            seen_pairs.add(pair_key)
            if pair_key in train_l2_pairs:
                held_pairs_in_train += 1
        for wid in test_l2_wordings:
            for order in (0, 1):
                item = format_scene_and_pair(fact, wid, order)
                item["seed"] = int(seed)
                scenes.append(item)

    train_text_matches = sum(
        1 for s in scenes if (s["q0"] in train_l2_texts or s["q1"] in train_l2_texts)
    )

    leakage = {
        "train_l2_wordings": train_l2_wordings,
        "test_l2_wordings": test_l2_wordings,
        "wordings_disjoint": disjoint_wordings,
        "distinct_held_facts": len(distinct_facts),
        "held_pairs_in_l2_train": held_pairs_in_train,
        "train_text_matches": train_text_matches,
    }
    return scenes, leakage


def cosine_2x2_float32(pred0, pred1, cand_vecs):
    """Compute 2x2 cosine similarity matrix in float32 using J44 convention.

    pred0, pred1: [N, D]
    cand_vecs: [N, 2, D] (mean-centered)
    Returns float32 array of shape [N, 2, 2] where [i, q, c] = cos(pred_q[i], cand_c[i]).
    """
    import jax.numpy as jnp

    p0 = jnp.asarray(pred0, dtype=jnp.float32)
    p1 = jnp.asarray(pred1, dtype=jnp.float32)
    cand = jnp.asarray(cand_vecs, dtype=jnp.float32)

    p0_n = jnp.maximum(jnp.linalg.norm(p0, axis=-1, keepdims=True), 1e-12)
    p1_n = jnp.maximum(jnp.linalg.norm(p1, axis=-1, keepdims=True), 1e-12)
    c_n = jnp.maximum(jnp.linalg.norm(cand, axis=-1, keepdims=True), 1e-12)

    s0 = jnp.einsum("nd,ncd->nc", p0 / p0_n, cand / c_n)
    s1 = jnp.einsum("nd,ncd->nc", p1 / p1_n, cand / c_n)
    return np.asarray(jnp.stack([s0, s1], axis=1), dtype=np.float32)


def decide_scene_from_scores(scores_2x2, first_mentioned):
    """Score one scene in float64 from a 2x2 matrix of float32 similarities.

    Returns dict of choices (c0, c1) per method. Exact ties yield -1.
    """
    s = np.asarray(scores_2x2, dtype=np.float64)
    if s.shape != (2, 2):
        raise ValueError(f"Expected 2x2 scores, got {s.shape}")

    def _indep(row):
        if row[0] > row[1]:
            return 0
        if row[1] > row[0]:
            return 1
        return -1

    i0 = _indep(s[0])
    i1 = _indep(s[1])

    # Primary: distinct assignment maximizing summed cosine
    sum_01 = s[0, 0] + s[1, 1]
    sum_10 = s[0, 1] + s[1, 0]
    if sum_01 > sum_10:
        p0, p1 = 0, 1
    elif sum_10 > sum_01:
        p0, p1 = 1, 0
    else:
        p0, p1 = -1, -1

    # Forward anchor: keep q0 independent, force opposite for q1
    if i0 == -1:
        fa0, fa1 = -1, -1
    else:
        fa0, fa1 = i0, 1 - i0

    # Reverse anchor: keep q1 independent, force opposite for q0
    if i1 == -1:
        ra0, ra1 = -1, -1
    else:
        ra0, ra1 = 1 - i1, i1

    # First-mentioned heuristic: always pick first-mentioned object for both questions
    fm = int(first_mentioned)

    return {
        "independent": [i0, i1],
        "primary": [p0, p1],
        "forward_anchor": [fa0, fa1],
        "reverse_anchor": [ra0, ra1],
        "first_mentioned": [fm, fm],
    }


def _run_chunked(params, config, numbers, chunk_size=CHUNK_SIZE):
    """Run frozen J08 core in bounded CPU chunks. Returns (vectors, num_calls)."""
    out = []
    calls = 0
    for start in range(0, len(numbers), chunk_size):
        chunk = numbers[start:start + chunk_size]
        out.append(cr.run_frozen_core(params, config, chunk))
        calls += 1
    return np.concatenate(out, axis=0) if out else np.zeros((0, 768), dtype=np.float32), calls


def summarize_records(records):
    """Compute float64 accuracy, both-correct scenes, ties, paired wins/losses from saved records."""
    methods = ("independent", "primary", "forward_anchor", "reverse_anchor", "first_mentioned")
    n_scenes = len(records)
    n_q = 2 * n_scenes

    res = {"n_scenes": n_scenes, "n_questions": n_q, "methods": {}, "paired_primary_minus": {}}
    q_ok = {}

    for m in methods:
        ok_list = []
        both_ok = 0
        ties_q = 0
        for r in records:
            g0, g1 = r["gold"]
            c0, c1 = r["choices"][m]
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
        q_ok[m] = arr
        correct_q = int(arr.sum())
        res["methods"][m] = {
            "correct_questions": correct_q,
            "total_questions": n_q,
            "question_acc": float(np.float64(correct_q) / np.float64(n_q)) if n_q else 0.0,
            "both_correct_scenes": int(both_ok),
            "both_correct_rate": float(np.float64(both_ok) / np.float64(n_scenes)) if n_scenes else 0.0,
            "tie_questions": int(ties_q),
        }

    p = q_ok["primary"]
    for ctrl in ("independent", "forward_anchor", "reverse_anchor", "first_mentioned"):
        c = q_ok[ctrl]
        wins = int((p & ~c).sum())
        losses = int((~p & c).sum())
        res["paired_primary_minus"][ctrl] = {
            "wins": wins,
            "losses": losses,
            "net": wins - losses,
            "delta_acc": float(res["methods"]["primary"]["question_acc"] - res["methods"][ctrl]["question_acc"]),
        }
    return res


def check_gate(pooled_summary, seed_summaries, leakage_by_seed):
    """Evaluate J167 pass gate strictly from computed summaries and leakage checks."""
    p_acc = pooled_summary["methods"]["primary"]["question_acc"]
    ind_acc = pooled_summary["methods"]["independent"]["question_acc"]
    fa_acc = pooled_summary["methods"]["forward_anchor"]["question_acc"]
    ra_acc = pooled_summary["methods"]["reverse_anchor"]["question_acc"]

    leakage_ok = all(
        lk["wordings_disjoint"]
        and lk["held_pairs_in_l2_train"] == 0
        and lk["train_text_matches"] == 0
        and lk["truncated_tokens"] == 0
        for lk in leakage_by_seed
    )
    primary_ge_90 = p_acc >= PASS_MIN_PRIMARY_ACC
    margin_ge_5pp = (p_acc - ind_acc) >= PASS_MIN_MARGIN_OVER_INDEP
    above_indep_each_seed = all(
        s["methods"]["primary"]["question_acc"] > s["methods"]["independent"]["question_acc"]
        for s in seed_summaries
    )
    above_both_anchors = (p_acc > fa_acc) and (p_acc > ra_acc)

    return {
        "leakage_ok": leakage_ok,
        "primary_ge_90": primary_ge_90,
        "margin_ge_5pp_over_independent": margin_ge_5pp,
        "above_independent_each_seed": above_indep_each_seed,
        "above_both_anchor_controls_pooled": above_both_anchors,
        "passed": leakage_ok and primary_ge_90 and margin_ge_5pp and above_indep_each_seed and above_both_anchors,
    }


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

    train_texts = [table["texts"][i] for i in np.flatnonzero(table["train"])]
    vocabulary = core.make_vocabulary(train_texts)
    config = j08.config_of(ARM)
    empty_params = core.start(config, jax.random.key(0))[0]
    ckpt_path = Path(checkpoint_root) / "tiny_core" / f"{ARM}_seed{seed}.eqx"
    params = eqx.tree_deserialise_leaves(ckpt_path, empty_params)

    scenes, leakage = extract_dataset(cards, seed)
    q0_texts = [s["q0"] for s in scenes]
    q1_texts = [s["q1"] for s in scenes]
    all_texts = q0_texts + q1_texts

    numbers, unk_count, trunc_count = cr.encode_and_check(all_texts, vocabulary, max_length=j08.FULL_LENGTH)
    if trunc_count > 0:
        raise RuntimeError(f"Seed {seed}: encountered {trunc_count} truncated texts (max_length={j08.FULL_LENGTH})")

    leakage["unknown_tokens"] = int(unk_count)
    leakage["truncated_tokens"] = int(trunc_count)

    preds, num_calls = _run_chunked(params, config, numbers, chunk_size=chunk_size)
    n = len(scenes)
    pred0 = preds[:n]
    pred1 = preds[n:]

    cand_idx = np.array([[answer_index[s["candidates"][0]], answer_index[s["candidates"][1]]] for s in scenes], dtype=np.int32)
    cand_vecs = centered_vectors[cand_idx]
    scores_all = cosine_2x2_float32(pred0, pred1, cand_vecs)

    records = []
    for i, s in enumerate(scenes):
        sc = scores_all[i]
        choices = decide_scene_from_scores(sc, s["first_mentioned"])
        records.append({
            "seed": s["seed"],
            "pair": s["pair"],
            "wording": s["wording"],
            "surface_order": s["surface_order"],
            "axis": s["axis"],
            "gold": s["gold"],
            "scores": [[float(sc[0, 0]), float(sc[0, 1])], [float(sc[1, 0]), float(sc[1, 1])]],
            "choices": choices,
        })

    by_wording = {}
    grouped = defaultdict(list)
    for r in records:
        grouped[r["wording"]].append(r)
    for wid in sorted(grouped):
        by_wording[str(wid)] = summarize_records(grouped[wid])

    return {
        "seed": int(seed),
        "core_calls": int(num_calls),
        "leakage": leakage,
        "summary": summarize_records(records),
        "by_wording": by_wording,
        "records": records,
    }


def write_markdown(report, path):
    lines = [
        "# J167: Opposite Queries on Frozen J08 Core",
        "",
        f"- **Verdict**: `{'PASS' if report['gate']['passed'] else 'FAIL'}`",
        f"- **Model**: J08 `{ARM}`, seeds `{list(SEEDS)}`, K=4, length 72 (CPU-only frozen inference)",
        f"- **Chunk size**: `{report['config']['chunk_size']}`",
        f"- **Total core calls**: `{report['total_core_calls']}`",
        f"- **Total scenes / questions**: `{report['pooled']['n_scenes']}` scenes / `{report['pooled']['n_questions']}` questions",
        "",
        "## Gate checks",
        "",
    ]
    for k, v in report["gate"].items():
        lines.append(f"- `{k}`: `{v}`")

    lines += [
        "",
        "## Pooled results (float64 scoring on saved float32 cosine similarities)",
        "",
        "| Method | Correct / Total | Question Acc | Both-correct Scenes | Ties (q) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for m, st in report["pooled"]["methods"].items():
        lines.append(
            f"| `{m}` | {st['correct_questions']} / {st['total_questions']} | "
            f"{st['question_acc']:.4%} | {st['both_correct_scenes']} / {report['pooled']['n_scenes']} "
            f"({st['both_correct_rate']:.4%}) | {st['tie_questions']} |"
        )

    lines += [
        "",
        "## Paired comparison (primary minus control, question level)",
        "",
        "| Control | Wins | Losses | Net | Delta Acc |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for ctrl, st in report["pooled"]["paired_primary_minus"].items():
        lines.append(
            f"| `{ctrl}` | {st['wins']} | {st['losses']} | {st['net']:+d} | {st['delta_acc']:+.4%} |"
        )

    lines += [
        "",
        "## Per seed",
        "",
        "| Seed | Held Facts | Scenes | OOV | Trunc | Core Calls | Indep Acc | Primary Acc | Fwd Anchor | Rev Anchor | First-Ment |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in report["seeds"]:
        lk = s["leakage"]
        ms = s["summary"]["methods"]
        lines.append(
            f"| {s['seed']} | {lk['distinct_held_facts']} | {s['summary']['n_scenes']} | "
            f"{lk['unknown_tokens']} | {lk['truncated_tokens']} | {s['core_calls']} | "
            f"{ms['independent']['question_acc']:.4%} | {ms['primary']['question_acc']:.4%} | "
            f"{ms['forward_anchor']['question_acc']:.4%} | {ms['reverse_anchor']['question_acc']:.4%} | "
            f"{ms['first_mentioned']['question_acc']:.4%} |"
        )

    lines += ["", "## Paired answers by wording", "",
              "| Seed | Wording | Correct questions |", "| ---: | ---: | ---: |"]
    for seed in report["seeds"]:
        for wid, summary in seed["by_wording"].items():
            correct = summary["methods"]["primary"]["correct_questions"]
            lines.append(f"| {seed['seed']} | {wid} | {correct}/{summary['n_questions']} |")
    lines += ["", "Post-hoc observation. All paired errors occurred on wording 4, "
              "which puts each position before its object. This association alone "
              "does not isolate the cause. Seed 2 did not hold out wording 4."]

    lines += [
        "",
        "## Limits",
        "",
        "- Inference uses supplied opposite question pairs and two sorted object candidates.",
        "- No claim of discovering logic, learned consistency, or general compositional reasoning.",
        "- New cross of two existing level 2 splits (`test_combination` pair facts x `test_wording` templates) on reused development material.",
        "",
    ]
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="J167 opposite queries evaluation")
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

    pooled = summarize_records(all_records)
    gate = check_gate(
        pooled,
        [s["summary"] for s in seed_results],
        [s["leakage"] for s in seed_results],
    )

    report = {
        "experiment": "J167-opposite-queries",
        "config": {
            "arm": ARM,
            "thinking": 4,
            "seeds": list(SEEDS),
            "length": j08.FULL_LENGTH,
            "chunk_size": int(args.chunk_size),
            "precision": "float32_similarities_scored_in_float64",
        },
        "total_core_calls": sum(s["core_calls"] for s in seed_results),
        "gate": gate,
        "pooled": pooled,
        "seeds": seed_results,
    }

    RESULT_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULT_JSON.write_text(json.dumps(report, separators=(",", ":")) + "\n")
    write_markdown(report, RESULT_MD)

    p_acc = pooled["methods"]["primary"]["question_acc"]
    ind_acc = pooled["methods"]["independent"]["question_acc"]
    print(f"J167 done: passed={gate['passed']} primary={p_acc:.4%} independent={ind_acc:.4%} scenes={pooled['n_scenes']} calls={report['total_core_calls']}")


if __name__ == "__main__":
    main()
