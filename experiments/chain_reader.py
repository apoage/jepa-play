"""J44: does breaking a longer chain question into atomic reads help the frozen J08 text core?

Bounded bridge to explicit multi-step inference:
- Frozen J08 InfoNCE core (seeds 0, 1, 2; length 72; K=4) reads one clause at a time via WORDINGS_2[1].
- A symbolic directed reachability routine composes the predicted left->right edges into left/right/cannot tell.
- Controls: direct (full chain via WORDINGS_3[0]), first (first-mentioned always left),
  swapped (atomic clause with left/right swapped, keeping names and question unchanged).

No claim of learned chaining, JEPA superiority, or beating a parser/join.
"""
import argparse
import json
import re
import sys
import time
from collections import defaultdict, deque
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import solved_toddler as j07
from experiments import tiny_core as j08
from jepa_play import core
from jepa_play.cards.ladder import CANNOT_TELL, OF, OPPOSITE, WORDINGS_2, WORDINGS_3, make_ladder

SEEDS = (0, 1, 2)
ARM = "infonce"
LENGTHS = (3, 4)  # edge counts: 4 objects -> 3 edges, 5 objects -> 4 edges
CLASSES = ("left", "right", CANNOT_TELL)
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}
EDGE_CLAUSE_RE = re.compile(r"^the ([a-z]+) is (left|right) of the ([a-z]+)$")
QUESTION_RE = re.compile(r"^where is the ([a-z]+) from the ([a-z]+)\?$")

PASS_MIN_CORRECT = 192
PASS_MIN_MARGIN = 24
PASS_MIN_PER_CLASS = 60

RESULT_JSON = ROOT / "notes" / "results" / "chain-reader.json"
RESULT_MD = ROOT / "notes" / "results" / "chain-reader.md"


def _load_j08_table(seed, data_root):
    """Load J08 table with j07.OUT temporarily pointed at data_root / 'solved'."""
    old_out = j07.OUT
    j07.OUT = Path(data_root) / "solved"
    try:
        return j08.make_rows(seed)
    finally:
        j07.OUT = old_out


def format_clause(a, side, b):
    """Format one directed fact as WORDINGS_3[0] clause."""
    one_fact = WORDINGS_3[0][0]
    return one_fact.format(a=a, of=OF[side], b=b)


def swap_clause_direction(clause):
    """Swap left/right in a surface clause while keeping object names in place."""
    match = EDGE_CLAUSE_RE.match(clause)
    if not match:
        raise ValueError(f"Unrecognized clause: {clause!r}")
    a, side, b = match.groups()
    return format_clause(a, OPPOSITE[side], b)


def extract_surface_names(clause):
    """Extract the two mentioned object names in surface order. Returns (a, b) with no direction."""
    match = EDGE_CLAUSE_RE.match(clause)
    if not match:
        raise ValueError(f"Unrecognized clause: {clause!r}")
    return match.group(1), match.group(3)


def parse_surface_question(question):
    """Extract (x, y) from WORDINGS_3[0] question."""
    match = QUESTION_RE.match(question)
    if not match:
        raise ValueError(f"Unrecognized question: {question!r}")
    return match.group(1), match.group(2)


def generate_variants(cards, seed):
    """Generate one controlled textual variant per test_longer card in ladder order via default_rng(seed+12000).

    Returns list of dicts with surface-only fields for policy plus metadata for scoring.
    """
    rng = np.random.default_rng(seed + 12000)
    one_fact, glue, ask_where = WORDINGS_3[0]
    variants = []
    for card_idx, card in enumerate(cards):
        if card["split"] != "test_longer":
            continue
        facts, ask = card["recipe"]
        if ask[0] != "where":
            raise ValueError(f"Unexpected ask on test_longer card {card_idx}: {ask!r}")
        perm = rng.permutation(len(facts))
        clauses = []
        gold_left_right = []  # for offline edge scoring only
        for i in perm:
            a, side, b = facts[i]
            if side not in ("left", "right"):
                raise ValueError(f"Unexpected side {side!r} in chain fact")
            # Mirror with probability 0.5
            if rng.random() < 0.5:
                sa, sside, sb = a, side, b
            else:
                sa, sside, sb = b, OPPOSITE[side], a
            clauses.append(one_fact.format(a=sa, of=OF[sside], b=sb))
            gold_left_right.append((a, b) if side == "left" else (b, a))
        x, y = ask[1], ask[2]
        question = ask_where.format(x=x, y=y)
        direct_text = f"{glue.join(clauses)}. {question}"
        variants.append({
            "card_idx": card_idx,
            "edges": len(facts),
            "clauses": clauses,
            "question": question,
            "direct_text": direct_text,
            "endpoints": (x, y),
            "gold_edges": gold_left_right,
            "gold_answer": card["answer"],
            "recipe": card["recipe"],
        })
    return variants


def reachable(edges, start, target):
    """True iff there is a directed path start -> ... -> target in edges [(u, v), ...]."""
    adj = defaultdict(list)
    for u, v in edges:
        adj[u].append(v)
    seen = {start}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node == target:
            return True
        for nxt in adj.get(node, ()):
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
    return False


def decide_from_edges(edges, x, y):
    """Compose directed left->right edges into left / right / cannot tell."""
    xy = reachable(edges, x, y)
    yx = reachable(edges, y, x)
    if xy and not yx:
        return "left"
    if yx and not xy:
        return "right"
    return CANNOT_TELL


def rank_candidates_jax(pred_vectors, candidate_vectors):
    """Cosine ranking in JAX. Returns winner index per row, or -1 for an exact tie.

    pred_vectors: [N, D]
    candidate_vectors: [N, C, D] (mean-centered)
    """
    import jax.numpy as jnp

    pred = jnp.asarray(pred_vectors, dtype=jnp.float32)
    cand = jnp.asarray(candidate_vectors, dtype=jnp.float32)
    pred_norm = jnp.maximum(jnp.linalg.norm(pred, axis=-1, keepdims=True), 1e-12)
    cand_norm = jnp.maximum(jnp.linalg.norm(cand, axis=-1, keepdims=True), 1e-12)
    scores = jnp.einsum("nd,ncd->nc", pred / pred_norm, cand / cand_norm)
    best = jnp.max(scores, axis=-1, keepdims=True)
    is_best = scores == best
    n_best = jnp.sum(is_best, axis=-1)
    arg = jnp.argmax(scores, axis=-1)
    winner = jnp.where(n_best == 1, arg, -1)
    return np.asarray(winner, dtype=np.int32)


def encode_and_check(texts, vocabulary, max_length=j08.FULL_LENGTH):
    """Encode texts with core.encode_words and count unknown/truncated tokens."""
    rows = np.full((len(texts), max_length), core.PAD, dtype=np.int32)
    unknown_count = 0
    truncated_count = 0
    for r, text in enumerate(texts):
        tokens = core.split_words(text)
        if len(tokens) > max_length:
            truncated_count += 1
            tokens = tokens[:max_length]
        for c, tok in enumerate(tokens):
            code = vocabulary.get(tok, core.UNKNOWN)
            if code == core.UNKNOWN:
                unknown_count += 1
            rows[r, c] = code
    return rows, unknown_count, truncated_count


def run_frozen_core(params, config, numbers):
    """Run frozen J08 core in JAX, returning predicted answer vectors [N, 768]."""
    model = core.with_parameters(config, params)
    return np.asarray(core.run_core(model, numbers, (config.thinking,))[1][config.thinking], dtype=np.float32)


def check_wording_in_training(cards):
    """Check whether WORDINGS_3[0] and WORDINGS_2[1] appear in training wordings for this seed."""
    l2_train_wordings = sorted({w for c in cards if c["level"] == 2 and c["split"] == "train" for w in c["wordings"]})
    l3_train_wordings = sorted({w for c in cards if c["level"] == 3 and c["split"] == "train" for w in c["wordings"]})
    return {
        "W2_1_in_train": 1 in l2_train_wordings,
        "W3_0_in_train": 0 in l3_train_wordings,
        "l2_train_wordings": l2_train_wordings,
        "l3_train_wordings": l3_train_wordings,
    }


def check_recipe_leakage(cards, variants):
    """Count how many test_longer full recipes appear in training cards."""
    train_recipes = {c["recipe"] for c in cards if c["split"] == "train"}
    leaked = sum(1 for v in variants if v["recipe"] in train_recipes)
    return leaked


def compute_metrics(records, edge_counts, gate_thresholds=None):
    """Compute counts, accuracies, per-class counts, paired gains/losses, and pass gate."""
    if gate_thresholds is None:
        gate_thresholds = (PASS_MIN_CORRECT, PASS_MIN_MARGIN, PASS_MIN_PER_CLASS)
    min_correct, min_margin, min_per_class = gate_thresholds
    methods = ("primary", "direct", "first", "swapped")
    n = len(records)
    truth = np.array([r["truth"] for r in records], dtype=np.int32)
    summary = {"n": n, "methods": {}, "paired_primary_minus": {}, "edges": edge_counts}
    correct_by_method = {}
    for m in methods:
        pred = np.array([r[m] for r in records], dtype=np.int32)
        ok = pred == truth
        correct_by_method[m] = ok
        per_class = {}
        for cid, cname in enumerate(CLASSES):
            mask = truth == cid
            per_class[cname] = {
                "correct": int(ok[mask].sum()),
                "total": int(mask.sum()),
                "acc": float(ok[mask].mean()) if mask.any() else 0.0,
            }
        summary["methods"][m] = {
            "correct": int(ok.sum()),
            "total": n,
            "acc": float(ok.mean()) if n else 0.0,
            "ties": int((pred == -1).sum()),
            "per_class": per_class,
        }
    p_ok = correct_by_method["primary"]
    for ctrl in ("direct", "first", "swapped"):
        c_ok = correct_by_method[ctrl]
        diff = int(p_ok.sum() - c_ok.sum())
        wins = int((p_ok & ~c_ok).sum())
        losses = int((~p_ok & c_ok).sum())
        summary["paired_primary_minus"][ctrl] = {
            "net": diff,
            "wins": wins,
            "losses": losses,
        }
    gate_primary = int(p_ok.sum()) >= min_correct
    gate_margins = {
        ctrl: summary["paired_primary_minus"][ctrl]["net"] >= min_margin
        for ctrl in ("direct", "first", "swapped")
    }
    gate_classes = {
        cname: summary["methods"]["primary"]["per_class"][cname]["correct"] >= min_per_class
        for cname in CLASSES
    }
    summary["gate"] = {
        "primary_ge_192": gate_primary,
        "margins_ge_24": gate_margins,
        "classes_ge_60": gate_classes,
        "passed_without_leakage": gate_primary and all(gate_margins.values()) and all(gate_classes.values()),
    }
    return summary


def evaluate_seed(seed, data_root, checkpoint_root):
    import equinox as eqx
    import jax

    t0 = time.perf_counter()
    table = _load_j08_table(seed, data_root)
    cards = table["cards"]
    answers = table["answers"]
    answer_index = {a: i for i, a in enumerate(answers)}
    centered_vectors = (np.asarray(table["answer_vectors"], dtype=np.float32) - np.asarray(table["mean"], dtype=np.float32))

    train_texts = [table["texts"][i] for i in np.flatnonzero(table["train"])]
    vocabulary = core.make_vocabulary(train_texts)
    config = j08.config_of(ARM)
    empty_params = core.start(config, jax.random.key(0))[0]
    ckpt_path = Path(checkpoint_root) / "tiny_core" / f"{ARM}_seed{seed}.eqx"
    params = eqx.tree_deserialise_leaves(ckpt_path, empty_params)

    variants = generate_variants(cards, seed)
    wording_info = check_wording_in_training(cards)
    leaked_recipes = check_recipe_leakage(cards, variants)

    # Build texts for direct, primary atomic reads, and swapped atomic reads.
    direct_texts = [v["direct_text"] for v in variants]
    atomic_question = WORDINGS_2[1][1].format(on="on the left")
    primary_texts = []
    swapped_texts = []
    edge_names = []  # surface (a, b) order per clause
    edge_gold = []   # gold (left, right) per clause
    edge_card_pos = []
    edge_lengths = []
    for vi, v in enumerate(variants):
        for ci, clause in enumerate(v["clauses"]):
            a, b = extract_surface_names(clause)
            primary_texts.append(f"{clause}. {atomic_question}")
            swapped_texts.append(f"{swap_clause_direction(clause)}. {atomic_question}")
            edge_names.append((a, b))
            edge_gold.append(v["gold_edges"][ci])
            edge_card_pos.append(vi)
            edge_lengths.append(v["edges"])

    direct_num, direct_unk, direct_trunc = encode_and_check(direct_texts, vocabulary)
    primary_num, primary_unk, primary_trunc = encode_and_check(primary_texts, vocabulary)
    swapped_num, swapped_unk, swapped_trunc = encode_and_check(swapped_texts, vocabulary)

    # Run frozen J08 core
    direct_pred_vec = run_frozen_core(params, config, direct_num)
    primary_pred_vec = run_frozen_core(params, config, primary_num)
    swapped_pred_vec = run_frozen_core(params, config, swapped_num)

    # Rank direct control among [left, right, cannot tell]
    direct_cand_idx = np.array([answer_index[c] for c in CLASSES], dtype=np.int32)
    direct_cand_vec = np.broadcast_to(centered_vectors[direct_cand_idx][None, :, :], (len(variants), 3, 768))
    direct_winners = rank_candidates_jax(direct_pred_vec, direct_cand_vec)

    # Rank atomic edges among surface-order [a, b]
    pair_idx = np.array([[answer_index[a], answer_index[b]] for a, b in edge_names], dtype=np.int32)
    pair_cand_vec = centered_vectors[pair_idx]  # [E, 2, 768]
    primary_edge_win = rank_candidates_jax(primary_pred_vec, pair_cand_vec)
    swapped_edge_win = rank_candidates_jax(swapped_pred_vec, pair_cand_vec)

    # Assemble per-card edge lists (no direction hints to symbolic component)
    primary_edges_by_card = [[] for _ in variants]
    swapped_edges_by_card = [[] for _ in variants]
    first_edges_by_card = [[] for _ in variants]

    edge_stats = {L: {m: {"correct": 0, "total": 0, "ties": 0} for m in ("primary", "swapped", "first")} for L in LENGTHS}
    for ei, vi in enumerate(edge_card_pos):
        a, b = edge_names[ei]
        g_left, g_right = edge_gold[ei]
        L = edge_lengths[ei]

        # first control: first-mentioned always left
        first_edges_by_card[vi].append((a, b))
        edge_stats[L]["first"]["total"] += 1
        if (a, b) == (g_left, g_right):
            edge_stats[L]["first"]["correct"] += 1

        # primary neural read
        pw = int(primary_edge_win[ei])
        edge_stats[L]["primary"]["total"] += 1
        if pw == -1:
            edge_stats[L]["primary"]["ties"] += 1
        else:
            directed = (a, b) if pw == 0 else (b, a)
            primary_edges_by_card[vi].append(directed)
            if directed == (g_left, g_right):
                edge_stats[L]["primary"]["correct"] += 1

        # swapped neural read
        sw = int(swapped_edge_win[ei])
        edge_stats[L]["swapped"]["total"] += 1
        if sw == -1:
            edge_stats[L]["swapped"]["ties"] += 1
        else:
            directed = (a, b) if sw == 0 else (b, a)
            swapped_edges_by_card[vi].append(directed)
            if directed == (g_left, g_right):
                edge_stats[L]["swapped"]["correct"] += 1

    # Symbolic reachability composition + per-card records
    records_by_len = {L: [] for L in LENGTHS}
    for vi, v in enumerate(variants):
        x, y = parse_surface_question(v["question"])
        L = v["edges"]
        rec = {
            "card_idx": int(v["card_idx"]),
            "edges": L,
            "truth": CLASS_TO_ID[v["gold_answer"]],
            "direct": int(direct_winners[vi]),
            "primary": CLASS_TO_ID[decide_from_edges(primary_edges_by_card[vi], x, y)],
            "first": CLASS_TO_ID[decide_from_edges(first_edges_by_card[vi], x, y)],
            "swapped": CLASS_TO_ID[decide_from_edges(swapped_edges_by_card[vi], x, y)],
        }
        records_by_len[L].append(rec)

    leakage = {
        **wording_info,
        "held_out_full_recipes_in_train": leaked_recipes,
        "unknown_tokens": {
            "direct": direct_unk,
            "primary": primary_unk,
            "swapped": swapped_unk,
        },
        "truncated_tokens": {
            "direct": direct_trunc,
            "primary": primary_trunc,
            "swapped": swapped_trunc,
        },
        "passed": (
            leaked_recipes == 0
            and direct_unk == 0
            and primary_unk == 0
            and swapped_unk == 0
            and direct_trunc == 0
            and primary_trunc == 0
            and swapped_trunc == 0
        ),
    }

    by_length = {}
    for L in LENGTHS:
        by_length[str(L)] = compute_metrics(records_by_len[L], edge_stats[L])
        by_length[str(L)]["gate"]["passed"] = (
            by_length[str(L)]["gate"]["passed_without_leakage"] and leakage["passed"]
        )

    elapsed = time.perf_counter() - t0
    return {
        "seed": seed,
        "seconds": round(elapsed, 3),
        "leakage": leakage,
        "by_length": by_length,
        "cards": [r for L in LENGTHS for r in records_by_len[L]],
    }


def render_markdown(payload):
    lines = [
        "# J44: Chain Reader (Frozen J08 InfoNCE Core + Symbolic Reachability)",
        "",
        "## Summary",
        "",
        f"- Overall gate: **{'PASS' if payload['overall_passed'] else 'FAIL'}**",
        f"- Arm: `{payload['config']['arm']}`, K=`{payload['config']['thinking']}`, length=`{payload['config']['full_length']}`, seeds=`{payload['config']['seeds']}`",
        "- Synthetic scaffolding: each clause is formatted with `WORDINGS_3[0]` and independently shuffled + mirrored (p=0.5) using `default_rng(seed + 12000)`. Primary parses `(a, b)` in surface order from each clause via regex and queries the frozen core with `WORDINGS_2[1]` (`what is on the left?`). A symbolic BFS reachability routine composes predicted directed edges.",
        "- Disclosure: fixed wordings (`WORDINGS_3[0]`, `WORDINGS_2[1]`) may or may not be held out for a given seed; atomic facts may have been seen in training. No claim of learned chaining, JEPA superiority, or beating a parser/join.",
        "",
        "## Wording & Leakage Checks",
        "",
        "| Seed | W2[1] trained | W3[0] trained | Held-out full recipes in train | Unknown tokens (D/P/S) | Truncated (D/P/S) | Leakage pass |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["seeds"]:
        lk = s["leakage"]
        u = lk["unknown_tokens"]
        t = lk["truncated_tokens"]
        lines.append(
            f"| {s['seed']} | {lk['W2_1_in_train']} | {lk['W3_0_in_train']} | {lk['held_out_full_recipes_in_train']} | "
            f"{u['direct']}/{u['primary']}/{u['swapped']} | {t['direct']}/{t['primary']}/{t['swapped']} | {lk['passed']} |"
        )

    lines += [
        "",
        "## Whole-Chain Accuracy (out of 240)",
        "",
        "| Seed | Edges | Primary | Direct | First | Swapped | P-D | P-F | P-S | L/R/CT (Primary) | Gate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["seeds"]:
        for L in ("3", "4"):
            m = s["by_length"][L]
            pm = m["methods"]["primary"]
            dm = m["methods"]["direct"]
            fm = m["methods"]["first"]
            sm = m["methods"]["swapped"]
            pd = m["paired_primary_minus"]["direct"]["net"]
            pf = m["paired_primary_minus"]["first"]["net"]
            ps = m["paired_primary_minus"]["swapped"]["net"]
            pc = pm["per_class"]
            lrc = f"{pc['left']['correct']}/{pc['right']['correct']}/{pc['cannot tell']['correct']}"
            lines.append(
                f"| {s['seed']} | {L} | {pm['correct']}/240 ({pm['acc']:.3f}) | {dm['correct']}/240 ({dm['acc']:.3f}) | "
                f"{fm['correct']}/240 ({fm['acc']:.3f}) | {sm['correct']}/240 ({sm['acc']:.3f}) | "
                f"{pd:+d} | {pf:+d} | {ps:+d} | {lrc} | {'PASS' if m['gate']['passed'] else 'FAIL'} |"
            )

    lines += [
        "",
        "## Edge Orientation Accuracy",
        "",
        "| Seed | Edges | Primary | Swapped | First | Primary ties | Swapped ties |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in payload["seeds"]:
        for L in ("3", "4"):
            e = s["by_length"][L]["edges"]
            ep, es, ef = e["primary"], e["swapped"], e["first"]
            lines.append(
                f"| {s['seed']} | {L} | {ep['correct']}/{ep['total']} ({ep['correct']/ep['total']:.3f}) | "
                f"{es['correct']}/{es['total']} ({es['correct']/es['total']:.3f}) | "
                f"{ef['correct']}/{ef['total']} ({ef['correct']/ef['total']:.3f}) | "
                f"{ep['ties']} | {es['ties']} |"
            )

    lines += [
        "",
        "## Reading cost and interpretation",
        "",
        "Across the three checkpoints, direct answering uses 1,440 whole-question inputs. "
        "The primary method uses 5,040 single-clause inputs followed by graph search. "
        "The swapped control uses another 5,040. The first-mention rule needs no model reads. "
        "These counts describe inputs before batching. They do not measure speed.",
        "",
        "The reader chooses between two supplied object names. Direct answering chooses "
        "among three relation labels. The comparison measures the combined effect of "
        "decomposition, candidate restriction and the supplied graph algorithm.",
        "",
        "Reproduction requires the local J08 InfoNCE checkpoints in `.checkpoints/tiny_core` "
        "and the matching J07 answer-vector files in `.data/solved`.",
        "",
        "## Runtime & Reproduce",
        "",
        f"- Total elapsed seconds: `{payload['total_seconds']}`",
        "- Reproduce:",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.chain_reader",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_chain_reader.py",
        "```",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="J44 chain reader evaluation")
    parser.add_argument("--data-root", type=Path, default=ROOT / ".data")
    parser.add_argument("--checkpoint-root", type=Path, default=ROOT / ".checkpoints")
    parser.add_argument("--out-json", type=Path, default=RESULT_JSON)
    parser.add_argument("--out-md", type=Path, default=RESULT_MD)
    args = parser.parse_args()

    t_all = time.perf_counter()
    seed_results = [evaluate_seed(s, args.data_root, args.checkpoint_root) for s in SEEDS]
    overall_passed = all(
        sr["by_length"][str(L)]["gate"]["passed"]
        for sr in seed_results
        for L in LENGTHS
    )
    payload = {
        "task": "J44-chain-reader",
        "config": {
            "arm": ARM,
            "seeds": list(SEEDS),
            "lengths": list(LENGTHS),
            "full_length": j08.FULL_LENGTH,
            "thinking": j08.COMMON["thinking"],
            "core": asdict(j08.config_of(ARM)),
            "classes": list(CLASSES),
            "thresholds": {
                "min_correct": PASS_MIN_CORRECT,
                "min_margin": PASS_MIN_MARGIN,
                "min_per_class": PASS_MIN_PER_CLASS,
            },
        },
        "overall_passed": overall_passed,
        "total_seconds": round(time.perf_counter() - t_all, 3),
        "seeds": seed_results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n")
    args.out_md.write_text(render_markdown(payload))
    print(f"J44 overall_passed={overall_passed} total_seconds={payload['total_seconds']:.3f}")
    for sr in seed_results:
        for L in ("3", "4"):
            m = sr["by_length"][L]
            pm = m["methods"]["primary"]
            dm = m["methods"]["direct"]
            fm = m["methods"]["first"]
            sm = m["methods"]["swapped"]
            print(
                f"seed={sr['seed']} L={L}: primary={pm['correct']}/240 "
                f"direct={dm['correct']} first={fm['correct']} swapped={sm['correct']} "
                f"gate={m['gate']['passed']}"
            )


if __name__ == "__main__":
    main()
