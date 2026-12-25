"""Train-only mutual similarity margin calibration against J77 false edges.

R4 round 2 (J78-orphan-margin):
For each unique reciprocal nearest-neighbor edge (i, j) from the unchanged
J76 matcher on a live numeric matrix, compute:

    score = min(
        cos(i, j) - max_{k != i, k != j} cos(i, k),
        cos(j, i) - max_{k != j, k != i} cos(j, k),
    )

No rematching. Calibrate ONLY on the 80 training association vectors
(J75 order seed 75): the complete 80-vector pool plus all 80 single
deletions, using training country membership to identify false edges.
Freeze:

    threshold = max(observed false edge scores) if any else 0.0

Accept an edge iff score > threshold (strict inequality; equality rejected).

Evaluate on the J77 leave-one-out setup (eval seed 76, 92 live (91, d)
matrices) with no metadata, missing rows, labels, or full memory at
inference. Also report the complete 92-vector eval pool, orphan refusals,
and coverage tradeoff vs raw J77 and the privileged frozen-memory control.

Predeclared PASS gates (no tuning):
- raw J76 reciprocal edge set on complete 92-vector pool reproduced exactly
- zero accepted false edges over all 92 deletion trials
- >= 30 accepted true matches (out of 45) on every deletion trial
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import blind_eval, multitoken, orphan
from experiments.name_context import sha256_file
from experiments.relation_cue import load_prompts_npz
from experiments.relations import ROOT
from tools.ro02_harvest import cues

TRAIN_SEED = blind_eval.TRAIN_SEED
EVAL_SEED = blind_eval.EVAL_SEED
J75_RESULTS_PATH = ROOT / "notes/results/blind-pairs.json"
J76_RESULTS_PATH = ROOT / "notes/results/blind-eval.json"
J77_RESULTS_PATH = ROOT / "notes/results/orphan.json"
MIN_TRUE_MATCHES = 30


def _normalize_edges(edges):
    return sorted([int(i), int(j)] if i < j else [int(j), int(i)] for i, j in edges)


def _cosine_gram(matrix):
    """Compute float32 cosine similarity Gram matrix with -inf diagonal."""
    x = jnp.asarray(matrix, dtype=jnp.float32)
    assert x.ndim == 2, f"expected 2D matrix, got {x.shape}"
    norms = jnp.linalg.norm(x, axis=1, keepdims=True)
    x_unit = jnp.where(norms > 0, x / jnp.maximum(norms, 1e-12), 0.0)
    gram = np.array(x_unit @ x_unit.T, dtype=np.float32, copy=True)
    np.fill_diagonal(gram, -np.inf)
    return gram


def score_reciprocal_edges(matrix, matcher=None):
    """Return raw reciprocal edges and their minimum mutual margin scores.

    Each item in the returned list is a tuple (i, j, score) with i < j.
    Matcher receives ONLY the live numeric matrix.
    """
    if matcher is None:
        matcher = blind_eval.reciprocal_nn_match

    raw_edges = matcher(matrix)
    if not raw_edges:
        return []

    gram = _cosine_gram(matrix)
    n = gram.shape[0]
    if n < 3:
        raise ValueError(f"need at least 3 rows to compute best-other margin, got {n}")

    scored = []
    for i_raw, j_raw in raw_edges:
        i, j = (int(i_raw), int(j_raw)) if int(i_raw) < int(j_raw) else (int(j_raw), int(i_raw))
        cos_ij = float(gram[i, j])

        row_i = gram[i].copy()
        row_i[j] = -np.inf
        best_other_i = float(np.max(row_i))

        row_j = gram[j].copy()
        row_j[i] = -np.inf
        best_other_j = float(np.max(row_j))

        margin_i = cos_ij - best_other_i
        margin_j = cos_ij - best_other_j
        score = min(margin_i, margin_j)
        scored.append((i, j, float(score)))

    scored.sort(key=lambda item: (item[0], item[1]))
    return scored


def filter_by_threshold(scored_edges, threshold):
    """Accept edges with score strictly greater than threshold."""
    accepted = []
    rejected = []
    for i, j, score in scored_edges:
        if score > threshold:
            accepted.append((i, j, score))
        else:
            rejected.append((i, j, score))
    return accepted, rejected


def calibrate(x_train, train_countries, matcher=None):
    """Calibrate margin threshold on complete training pool plus all single deletions."""
    n = int(x_train.shape[0])
    assert n == len(train_countries)
    assert n >= 3

    false_records = []
    n_true_seen = 0
    n_false_seen = 0

    # Complete training pool (deleted_id=None).
    for i, j, score in score_reciprocal_edges(x_train, matcher=matcher):
        if train_countries[i] == train_countries[j]:
            n_true_seen += 1
        else:
            n_false_seen += 1
            false_records.append(
                dict(
                    deleted_id=None,
                    i=int(i),
                    j=int(j),
                    countries=[train_countries[i], train_countries[j]],
                    score=float(score),
                )
            )

    # All single-vector deletions on the training pool.
    for deleted_id in range(n):
        live_ids = [idx for idx in range(n) if idx != deleted_id]
        x_live = x_train[jnp.asarray(live_ids, dtype=jnp.int32)]
        for li, lj, score in score_reciprocal_edges(x_live, matcher=matcher):
            gi, gj = live_ids[li], live_ids[lj]
            if gi > gj:
                gi, gj = gj, gi
            if train_countries[gi] == train_countries[gj]:
                n_true_seen += 1
            else:
                n_false_seen += 1
                false_records.append(
                    dict(
                        deleted_id=int(deleted_id),
                        i=int(gi),
                        j=int(gj),
                        countries=[train_countries[gi], train_countries[gj]],
                        score=float(score),
                    )
                )

    threshold = max(r["score"] for r in false_records) if false_records else 0.0
    return dict(
        n_train_vectors=n,
        n_calibration_matrices=n + 1,
        n_true_edges_seen=int(n_true_seen),
        n_false_edges_seen=int(n_false_seen),
        threshold=float(threshold),
        false_edges=false_records,
    )


def evaluate(x_eval, countries, is_capital, threshold, matcher=None, full_j76_edges=None):
    """Evaluate frozen margin threshold on complete eval pool and all single deletions."""
    n = int(x_eval.shape[0])
    assert n == len(countries) == len(is_capital)
    assert n >= 4 and n % 2 == 0
    n_pairs_total = n // 2
    n_pairs_remaining = n_pairs_total - 1

    country_to_ids = {}
    for idx, c in enumerate(countries):
        country_to_ids.setdefault(c, []).append(idx)
    assert all(len(ids) == 2 for ids in country_to_ids.values()), "expected 2 vectors per country"

    # Full eval pool.
    full_scored = score_reciprocal_edges(x_eval, matcher=matcher)
    full_raw_edges = _normalize_edges((i, j) for i, j, _ in full_scored)
    full_edges_reproduced = (
        full_raw_edges == _normalize_edges(full_j76_edges)
        if full_j76_edges is not None
        else True
    )
    full_acc, full_rej = filter_by_threshold(full_scored, threshold)
    full_acc_edges = _normalize_edges((i, j) for i, j, _ in full_acc)
    full_rej_edges = _normalize_edges((i, j) for i, j, _ in full_rej)
    full_acc_true = sum(1 for i, j in full_acc_edges if countries[i] == countries[j])
    full_acc_false = len(full_acc_edges) - full_acc_true

    # Leave-one-out deletion trials.
    trials = []
    failures = []
    total_true = 0
    total_false = 0
    raw_total_true = 0
    raw_total_false = 0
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

        raw_scored = score_reciprocal_edges(x_live, matcher=matcher)
        mapped_scored = []
        for li, lj, score in raw_scored:
            gi, gj = live_ids[li], live_ids[lj]
            if gi > gj:
                gi, gj = gj, gi
            mapped_scored.append((gi, gj, score))
        mapped_scored.sort(key=lambda item: (item[0], item[1]))

        acc_scored, rej_scored = filter_by_threshold(mapped_scored, threshold)
        raw_edges = [[i, j] for i, j, _ in mapped_scored]
        acc_edges = [[i, j] for i, j, _ in acc_scored]
        rej_edges = [[i, j] for i, j, _ in rej_scored]

        used = [idx for e in acc_edges for idx in e]
        assert len(used) == len(set(used)), f"duplicate vertex in trial {deleted_id}"
        assert deleted_id not in used, f"deleted id appeared in trial {deleted_id}"

        raw_true = sum(1 for i, j in raw_edges if countries[i] == countries[j])
        raw_false = len(raw_edges) - raw_true
        true_edges = [e for e in acc_edges if countries[e[0]] == countries[e[1]]]
        false_edges = [e for e in acc_edges if countries[e[0]] != countries[e[1]]]
        orphan_edge = next((e for e in acc_edges if orphan_id in e), None)
        orphan_matched = orphan_edge is not None
        unaffected_false = [e for e in false_edges if orphan_id not in e]

        # Privileged control: frozen full J76 raw edges with incident edge dropped.
        ctrl_edges = [e for e in full_raw_edges if deleted_id not in e]
        ctrl_true = sum(1 for i, j in ctrl_edges if countries[i] == countries[j])
        ctrl_false = len(ctrl_edges) - ctrl_true

        total_true += len(true_edges)
        total_false += len(false_edges)
        raw_total_true += raw_true
        raw_total_false += raw_false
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
            raw_edges=len(raw_edges),
            raw_true_matches=int(raw_true),
            raw_false_edges=int(raw_false),
            accepted_edges=len(acc_edges),
            rejected_edges=len(rej_edges),
            true_matches=len(true_edges),
            false_edges=len(false_edges),
            orphan_matched=bool(orphan_matched),
            orphan_edge=orphan_edge,
            unaffected_false_edges=len(unaffected_false),
            coverage=round(len(true_edges) / n_pairs_remaining, 6) if n_pairs_remaining > 0 else 0.0,
            control_true_matches=int(ctrl_true),
            control_false_edges=int(ctrl_false),
            edges=acc_edges,
            false_edge_list=false_edges,
            rejected_edge_list=rej_edges,
        )
        trials.append(trial)

        if false_edges or len(true_edges) < MIN_TRUE_MATCHES:
            failures.append(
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
        min_true_matches_at_least_30=(min_true >= MIN_TRUE_MATCHES),
    )

    return dict(
        n_eval_pairs=n_pairs_total,
        n_eval_vectors=n,
        n_trials=n,
        n_pairs_remaining=n_pairs_remaining,
        full_eval=dict(
            raw_edge_count=len(full_raw_edges),
            raw_true_pairs=sum(1 for i, j in full_raw_edges if countries[i] == countries[j]),
            raw_false_edges=sum(1 for i, j in full_raw_edges if countries[i] != countries[j]),
            accepted_edges=len(full_acc_edges),
            accepted_true_pairs=full_acc_true,
            accepted_false_edges=full_acc_false,
            rejected_edges=len(full_rej_edges),
            coverage=round(full_acc_true / n_pairs_total, 6) if n_pairs_total > 0 else 0.0,
            raw_edges=full_raw_edges,
            accepted_edge_list=full_acc_edges,
            rejected_edge_list=full_rej_edges,
        ),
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
            raw_j77_total_true_matches=int(raw_total_true),
            raw_j77_total_false_edges=int(raw_total_false),
            true_matches_delta_vs_raw_j77=int(total_true - raw_total_true),
            true_matches_delta_vs_control=int(total_true - ctrl_total_true),
        ),
        control_summary=dict(
            total_true_matches=int(ctrl_total_true),
            total_false_edges=int(ctrl_total_false),
            min_true_matches=int(ctrl_min_true),
        ),
        gates=dict(passed=all(checks.values()), checks=checks),
        trials=trials,
        failures=failures,
    )


def _build_shuffled_pool(pairs, all_prompt_vecs, seed):
    prompt_to_country = {}
    prompt_is_cap = {}
    prompt_list = []
    for g in pairs:
        country, capital, _, other = g
        p_cap = cues.prompt(country, capital, "association")
        p_oth = cues.prompt(country, other, "association")
        prompt_list.extend([p_cap, p_oth])
        prompt_to_country[p_cap] = country
        prompt_to_country[p_oth] = country
        prompt_is_cap[p_cap] = True
        prompt_is_cap[p_oth] = False
    prompt_list.sort()
    perm = np.random.default_rng(seed).permutation(len(prompt_list))
    shuffled_prompts = [prompt_list[int(i)] for i in perm]
    shuffled_countries = [prompt_to_country[p] for p in shuffled_prompts]
    shuffled_is_cap = [prompt_is_cap[p] for p in shuffled_prompts]
    x = jnp.stack([jnp.asarray(all_prompt_vecs[p], dtype=jnp.float32) for p in shuffled_prompts])
    return x, shuffled_countries, shuffled_is_cap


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

    j77 = json.loads(J77_RESULTS_PATH.read_text())
    assert actual_sha == j77["export_file_sha256"], "cache sha256 mismatch vs J77"

    # Build train pool (seed 75) and calibrate BEFORE building/running eval.
    x_train, tr_countries, _ = _build_shuffled_pool(train_pairs, all_prompt_vecs, TRAIN_SEED)
    assert x_train.shape[0] == 80
    calibration = calibrate(x_train, tr_countries, matcher=blind_eval.reciprocal_nn_match)
    threshold = calibration["threshold"]

    # Build eval pool (seed 76) and evaluate with frozen threshold.
    x_eval, ev_countries, ev_is_cap = _build_shuffled_pool(eval_pairs, all_prompt_vecs, EVAL_SEED)
    assert x_eval.shape[0] == 92
    result = evaluate(
        x_eval,
        ev_countries,
        ev_is_cap,
        threshold=threshold,
        matcher=blind_eval.reciprocal_nn_match,
        full_j76_edges=j76_rec_edges,
    )

    # Audit only after all predictions are frozen.
    checks = result["gates"]["checks"]
    checks["raw_j77_edges_reproduced"] = all(
        t["deleted_id"] == ref["deleted_id"]
        and sorted(t["edges"] + t["rejected_edge_list"]) == sorted(ref["edges"])
        for t, ref in zip(result["trials"], j77["trials"], strict=True)
    )
    result["gates"]["passed"] = all(checks.values())

    report = dict(
        train_seed=TRAIN_SEED,
        eval_seed=EVAL_SEED,
        goal_rule="none",
        deterministic=True,
        planning=False,
        cue="association_only",
        disjoint_full_names=not (set(train_names) & set(eval_names)),
        export_file_sha256=actual_sha,
        device=jax.devices()[0].device_kind,
        calibration=calibration,
        threshold=float(threshold),
        acceptance_rule="score > threshold (strict)",
        min_true_matches_gate=MIN_TRUE_MATCHES,
        **result,
    )

    out_path = ROOT / "notes/results/orphan-margin.json"
    out_path.write_text(json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n")
    size_bytes = out_path.stat().st_size

    print(
        f"device={report['device']} passed={report['gates']['passed']} "
        f"threshold={threshold:.6f} json_bytes={size_bytes}"
    )
    print("sha256:", report["export_file_sha256"])
    print("calibration:", json.dumps({k: v for k, v in calibration.items() if k != "false_edges"}))
    print("calibration_false_count:", len(calibration["false_edges"]))
    print("full_eval:", json.dumps({k: v for k, v in result["full_eval"].items() if not isinstance(v, list)}))
    print("summary:", json.dumps(result["summary"]))
    print("control_summary:", json.dumps(result["control_summary"]))
    print("gates:", result["gates"]["checks"])
    print("failures:", len(result["failures"]))


if __name__ == "__main__":
    main()
