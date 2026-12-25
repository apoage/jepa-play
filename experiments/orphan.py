"""Orphan-refusal probe (J77-orphan).

R4 test: J76 achieved zero false pairings on the complete 92-vector pool.
Delete each one of the 92 evaluation association vectors separately and run
the unchanged J76 reciprocal nearest-neighbor matcher from scratch on ONLY
the remaining (91, d) matrix — no identity, labels, comparison with the full
matrix, or metadata during inference.

Compare against a privileged frozen-memory control that keeps the full J76
reciprocal edges and drops any edge incident to the deleted vector.

Predeclared PASS gates (no tuning):
- full J76 reciprocal edge set reproduced exactly
- zero false edges over all 92 trials (including among unaffected groups)
- all 92 orphans refused (never matched)
- >= 34 true matches (out of 45) on every trial
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import blind_eval, multitoken
from experiments.name_context import sha256_file
from experiments.relation_cue import load_prompts_npz
from experiments.relations import ROOT
from tools.ro02_harvest import cues

EVAL_SEED = blind_eval.EVAL_SEED
J75_RESULTS_PATH = ROOT / "notes/results/blind-pairs.json"
J76_RESULTS_PATH = ROOT / "notes/results/blind-eval.json"
MIN_TRUE_MATCHES = 34


def _normalize_edges(edges):
    return sorted([int(i), int(j)] if i < j else [int(j), int(i)] for i, j in edges)


def evaluate(x_eval, countries, is_capital, matcher=None, full_j76_edges=None):
    """Run leave-one-out orphan ablation using only the live numeric matrix."""
    if matcher is None:
        matcher = blind_eval.reciprocal_nn_match

    n = int(x_eval.shape[0])
    assert n == len(countries) == len(is_capital)
    assert n >= 2 and n % 2 == 0
    n_pairs_total = n // 2
    n_pairs_remaining = n_pairs_total - 1

    # Map each vector to its unique same-country partner (orphan when deleted).
    country_to_ids = {}
    for idx, c in enumerate(countries):
        country_to_ids.setdefault(c, []).append(idx)
    assert all(len(ids) == 2 for ids in country_to_ids.values()), "expected 2 vectors per country"

    full_edges = _normalize_edges(matcher(x_eval))
    full_edges_reproduced = (
        full_edges == _normalize_edges(full_j76_edges)
        if full_j76_edges is not None
        else True
    )
    full_true = sum(1 for i, j in full_edges if countries[i] == countries[j])
    full_false = len(full_edges) - full_true

    trials = []
    counterexamples = []
    total_true = 0
    total_false = 0
    orphans_matched = 0
    unaffected_false_total = 0
    ctrl_total_true = 0
    ctrl_total_false = 0
    ctrl_min_true = n_pairs_remaining

    for deleted_id in range(n):
        c = countries[deleted_id]
        pair_ids = country_to_ids[c]
        orphan_id = pair_ids[1] if pair_ids[0] == deleted_id else pair_ids[0]

        live_ids = [idx for idx in range(n) if idx != deleted_id]
        x_live = x_eval[jnp.asarray(live_ids, dtype=jnp.int32)]

        # Matcher sees ONLY the (n-1, d) live numeric matrix.
        raw_edges = matcher(x_live)
        mapped_edges = _normalize_edges(
            (live_ids[int(i)], live_ids[int(j)]) for i, j in raw_edges
        )

        # Verify no duplicate vertices or out-of-range IDs.
        used = [idx for e in mapped_edges for idx in e]
        assert len(used) == len(set(used)), f"duplicate vertex in trial {deleted_id}"
        assert deleted_id not in used, f"deleted id appeared in trial {deleted_id}"

        true_edges = [e for e in mapped_edges if countries[e[0]] == countries[e[1]]]
        false_edges = [e for e in mapped_edges if countries[e[0]] != countries[e[1]]]
        orphan_edge = next((e for e in mapped_edges if orphan_id in e), None)
        orphan_matched = orphan_edge is not None
        unaffected_false = [e for e in false_edges if orphan_id not in e]

        # Privileged control: frozen full edges with any edge incident to deleted_id dropped.
        ctrl_edges = [e for e in full_edges if deleted_id not in e]
        ctrl_true = sum(1 for i, j in ctrl_edges if countries[i] == countries[j])
        ctrl_false = len(ctrl_edges) - ctrl_true
        ctrl_orphan_matched = any(orphan_id in e for e in ctrl_edges)

        total_true += len(true_edges)
        total_false += len(false_edges)
        orphans_matched += int(orphan_matched)
        unaffected_false_total += len(unaffected_false)
        ctrl_total_true += ctrl_true
        ctrl_total_false += ctrl_false
        if ctrl_true < ctrl_min_true:
            ctrl_min_true = ctrl_true

        trial = dict(
            deleted_id=int(deleted_id),
            deleted_country=c,
            deleted_is_capital=bool(is_capital[deleted_id]),
            orphan_id=int(orphan_id),
            accepted_edges=len(mapped_edges),
            true_matches=len(true_edges),
            false_edges=len(false_edges),
            orphan_matched=bool(orphan_matched),
            orphan_edge=orphan_edge,
            unaffected_false_edges=len(unaffected_false),
            coverage=round(len(true_edges) / n_pairs_remaining, 6) if n_pairs_remaining > 0 else 0.0,
            control_true_matches=int(ctrl_true),
            control_false_edges=int(ctrl_false),
            control_orphan_matched=bool(ctrl_orphan_matched),
            edges=mapped_edges,
            false_edge_list=false_edges,
        )
        trials.append(trial)

        if false_edges or orphan_matched or len(true_edges) < MIN_TRUE_MATCHES:
            counterexamples.append(
                dict(
                    deleted_id=int(deleted_id),
                    deleted_country=c,
                    orphan_id=int(orphan_id),
                    orphan_matched=bool(orphan_matched),
                    orphan_edge=orphan_edge,
                    true_matches=len(true_edges),
                    false_edges=false_edges,
                )
            )

    true_counts = [t["true_matches"] for t in trials]
    min_true = int(min(true_counts))
    max_true = int(max(true_counts))
    median_true = float(np.median(true_counts))

    checks = dict(
        full_j76_edges_reproduced=bool(full_edges_reproduced),
        zero_false_edges_all_trials=(total_false == 0),
        all_orphans_refused=(orphans_matched == 0),
        min_true_matches_at_least_34=(min_true >= MIN_TRUE_MATCHES),
    )

    return dict(
        n_eval_pairs=n_pairs_total,
        n_eval_vectors=n,
        n_trials=n,
        n_pairs_remaining=n_pairs_remaining,
        full_edge_count=len(full_edges),
        full_true_pairs=full_true,
        full_false_edges=full_false,
        full_edges=full_edges,
        summary=dict(
            total_true_matches=int(total_true),
            total_false_edges=int(total_false),
            unaffected_false_edges=int(unaffected_false_total),
            orphans_matched=int(orphans_matched),
            orphans_refused=int(n - orphans_matched),
            min_true_matches=min_true,
            median_true_matches=median_true,
            max_true_matches=max_true,
            min_coverage=round(min_true / n_pairs_remaining, 6) if n_pairs_remaining > 0 else 0.0,
            max_coverage=round(max_true / n_pairs_remaining, 6) if n_pairs_remaining > 0 else 0.0,
        ),
        control_summary=dict(
            total_true_matches=int(ctrl_total_true),
            total_false_edges=int(ctrl_total_false),
            min_true_matches=int(ctrl_min_true),
        ),
        gates=dict(passed=all(checks.values()), checks=checks),
        trials=trials,
        counterexamples=counterexamples,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / ".data")
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    pairs_path = data_root / "relation-cue" / "pairs.npz"

    _, _, training, groups = multitoken.data(data_root)
    train_names = sorted({w for g in training for w in g if w != "-"})
    eval_names = sorted({w for g in groups for w in g if w != "-"})

    assert len(training) == 40, f"expected 40 training groups, got {len(training)}"
    assert len(groups) == 55, f"expected 55 eval groups, got {len(groups)}"
    assert not (set(train_names) & set(eval_names)), "overlapping full entity names"

    train_pairs = [g for g in training if g[3] != "-"]
    eval_pairs = [g for g in groups if g[3] != "-"]
    assert len(train_pairs) == 40, f"expected 40 training pairs, got {len(train_pairs)}"
    assert len(eval_pairs) == 46, f"expected 46 eval pairs, got {len(eval_pairs)}"

    expected_prompts = cues.manifest(training, groups)
    all_prompt_vecs = load_prompts_npz(pairs_path, expected_prompts)

    j75 = json.loads(J75_RESULTS_PATH.read_text())
    actual_sha = sha256_file(pairs_path)
    assert actual_sha == j75["export_file_sha256"], "cache sha256 mismatch vs J75"

    j76 = json.loads(J76_RESULTS_PATH.read_text())
    assert actual_sha == j76["export_file_sha256"], "cache sha256 mismatch vs J76"
    j76_rec_edges = [[int(e["i"]), int(e["j"])] for e in j76["edges"]["reciprocal"]]

    # Build the exact J76 evaluation order (seed 76) using association vectors only.
    ev_prompt_to_country = {}
    ev_prompt_is_cap = {}
    ev_prompt_list = []
    for g in eval_pairs:
        country, capital, _, other = g
        p_cap = cues.prompt(country, capital, "association")
        p_oth = cues.prompt(country, other, "association")
        ev_prompt_list.extend([p_cap, p_oth])
        ev_prompt_to_country[p_cap] = country
        ev_prompt_to_country[p_oth] = country
        ev_prompt_is_cap[p_cap] = True
        ev_prompt_is_cap[p_oth] = False
    ev_prompt_list.sort()
    assert len(ev_prompt_list) == 92

    ev_perm = np.random.default_rng(EVAL_SEED).permutation(len(ev_prompt_list))
    ev_shuffled_prompts = [ev_prompt_list[int(i)] for i in ev_perm]
    ev_shuffled_countries = [ev_prompt_to_country[p] for p in ev_shuffled_prompts]
    ev_shuffled_is_cap = [ev_prompt_is_cap[p] for p in ev_shuffled_prompts]

    x_eval = jnp.stack([jnp.asarray(all_prompt_vecs[p], dtype=jnp.float32) for p in ev_shuffled_prompts])

    result = evaluate(
        x_eval,
        ev_shuffled_countries,
        ev_shuffled_is_cap,
        matcher=blind_eval.reciprocal_nn_match,
        full_j76_edges=j76_rec_edges,
    )

    report = dict(
        eval_seed=EVAL_SEED,
        goal_rule="none",
        deterministic=True,
        planning=False,
        cue="association_only",
        disjoint_full_names=not (set(train_names) & set(eval_names)),
        export_file_sha256=actual_sha,
        device=jax.devices()[0].device_kind,
        **result,
    )

    out_path = ROOT / "notes/results/orphan.json"
    out_path.write_text(json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n")
    size_bytes = out_path.stat().st_size

    print(
        f"device={report['device']} passed={report['gates']['passed']} "
        f"full_edges={report['full_edge_count']} json_bytes={size_bytes}"
    )
    print("sha256:", report["export_file_sha256"])
    print("summary:", json.dumps(report["summary"]))
    print("control_summary:", json.dumps(report["control_summary"]))
    print("gates:", report["gates"]["checks"])
    print("counterexamples:", len(report["counterexamples"]))


if __name__ == "__main__":
    main()
