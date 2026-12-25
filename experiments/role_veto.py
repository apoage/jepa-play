"""Anonymous role-axis sign veto on J78 margin-filtered reciprocal matches.

R4 round 3 (J79-role-veto):
Freeze on the 80 training association vectors (J75 order seed 75) BEFORE eval:
1. J78 strict train-only calibrated mutual margin threshold (`score > threshold`).
2. J75 greedy anonymous matching -> J72 unoriented axis `u` (no sign orientation,
   no role labels).
3. Center `c = median(x_train @ u)` (midpoint of the middle two for even n).

At inference on a live numeric matrix, compute raw J76 reciprocal edges, apply
the J78 margin threshold (for the primary arm), and veto any edge `(i, j)`
unless its centered projections `p_i = x_i @ u - c` and `p_j = x_j @ u - c` have
strictly opposite signs:

    (p_i > 0 and p_j < 0) or (p_i < 0 and p_j > 0)

Zero projections are rejected. No rematching. No role labels, metadata, missing
rows, or full memory at inference. Also reports the sign-only veto on raw J77
reciprocal edges (without the J78 margin filter).

Predeclared PASS gates (no tuning):
- raw J77 reciprocal edge set reproduced exactly on every deletion trial
- filtered J78 accepted edge set reproduced exactly on every deletion trial
- zero accepted false edges over all 92 deletion trials
- >= 30 accepted true matches (out of 45) on every deletion trial
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import anchor_sweep, blind_eval, blind_pairs, multitoken, orphan_margin
from experiments.name_context import sha256_file
from experiments.relation_cue import load_prompts_npz
from experiments.relations import ROOT
from tools.ro02_harvest import cues

TRAIN_SEED = blind_eval.TRAIN_SEED
EVAL_SEED = blind_eval.EVAL_SEED
J75_RESULTS_PATH = ROOT / "notes/results/blind-pairs.json"
J76_RESULTS_PATH = ROOT / "notes/results/blind-eval.json"
J77_RESULTS_PATH = ROOT / "notes/results/orphan.json"
J78_RESULTS_PATH = ROOT / "notes/results/orphan-margin.json"
MIN_TRUE_MATCHES = orphan_margin.MIN_TRUE_MATCHES


def _normalize_edges(edges):
    return sorted([int(i), int(j)] if i < j else [int(j), int(i)] for i, j in edges)


def fit_anonymous_role_axis(x_train):
    """Fit J75 greedy anonymous unoriented axis and median center on train pool only.

    Receives ONLY the numeric training matrix — no names, labels, or role metadata.
    """
    x = jnp.asarray(x_train, dtype=jnp.float32)
    n = int(x.shape[0])
    assert x.ndim == 2 and n % 2 == 0, f"expected even 2D matrix, got {x.shape}"

    greedy_pairs = blind_pairs.greedy_pair_match(x)
    idx_left = jnp.asarray([i for i, _ in greedy_pairs], dtype=jnp.int32)
    idx_right = jnp.asarray([j for _, j in greedy_pairs], dtype=jnp.int32)
    axis, top_eval = anchor_sweep.fit_unoriented_axis(x[idx_left], x[idx_right])

    train_proj = np.asarray(x @ axis, dtype=np.float32)
    center = float(np.median(train_proj))
    return dict(
        axis=np.asarray(axis, dtype=np.float32),
        center=center,
        top_eigenvalue=float(top_eval),
        n_train_vectors=n,
        n_train_pairs=len(greedy_pairs),
        greedy_pairs=[[int(i), int(j)] for i, j in greedy_pairs],
        n_train_centered_pos=int(np.sum(train_proj - center > 0.0)),
        n_train_centered_neg=int(np.sum(train_proj - center < 0.0)),
        n_train_centered_zero=int(np.sum(train_proj - center == 0.0)),
    )


def filter_by_opposite_sign(edges, matrix, axis, center):
    """Keep edge (i, j) iff centered projections have strictly opposite signs."""
    x = np.asarray(matrix, dtype=np.float32)
    u = np.asarray(axis, dtype=np.float32)
    centered = (x @ u) - np.float32(center)

    accepted = []
    vetoed = []
    for edge in edges:
        i, j = int(edge[0]), int(edge[1])
        pi = float(centered[i])
        pj = float(centered[j])
        if (pi > 0.0 and pj < 0.0) or (pi < 0.0 and pj > 0.0):
            accepted.append(edge)
        else:
            vetoed.append(edge)
    return accepted, vetoed


def evaluate(
    x_eval,
    countries,
    is_capital,
    threshold,
    axis,
    center,
    matcher=None,
    full_j76_edges=None,
):
    """Evaluate J78+role-veto (primary) and sign-only on raw J77 (secondary)."""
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
    full_scored = orphan_margin.score_reciprocal_edges(x_eval, matcher=matcher)
    full_raw_edges = _normalize_edges((i, j) for i, j, _ in full_scored)
    full_edges_reproduced = (
        full_raw_edges == _normalize_edges(full_j76_edges)
        if full_j76_edges is not None
        else True
    )
    full_j78_acc, full_j78_rej = orphan_margin.filter_by_threshold(full_scored, threshold)
    full_j78_edges = _normalize_edges((i, j) for i, j, _ in full_j78_acc)
    full_j78_rej_edges = _normalize_edges((i, j) for i, j, _ in full_j78_rej)

    full_acc, full_vetoed = filter_by_opposite_sign(full_j78_edges, x_eval, axis, center)
    full_sign_only_acc, full_sign_only_vetoed = filter_by_opposite_sign(
        full_raw_edges, x_eval, axis, center
    )

    def _count_tf(edge_list):
        t = sum(1 for i, j in edge_list if countries[i] == countries[j])
        return int(t), int(len(edge_list) - t)

    full_acc_true, full_acc_false = _count_tf(full_acc)
    full_j78_true, full_j78_false = _count_tf(full_j78_edges)
    full_so_true, full_so_false = _count_tf(full_sign_only_acc)

    # Leave-one-out deletion trials.
    trials = []
    failures = []
    total_true = 0
    total_false = 0
    j78_total_true = 0
    j78_total_false = 0
    raw_total_true = 0
    raw_total_false = 0
    so_total_true = 0
    so_total_false = 0
    orphans_matched = 0
    so_orphans_matched = 0
    unaffected_false_total = 0

    for deleted_id in range(n):
        c = countries[deleted_id]
        pair_ids = country_to_ids[c]
        orphan_id = pair_ids[1] if pair_ids[0] == deleted_id else pair_ids[0]

        live_ids = [idx for idx in range(n) if idx != deleted_id]
        x_live = x_eval[jnp.asarray(live_ids, dtype=jnp.int32)]

        raw_scored_local = orphan_margin.score_reciprocal_edges(x_live, matcher=matcher)
        j78_acc_local, j78_rej_local = orphan_margin.filter_by_threshold(raw_scored_local, threshold)

        raw_local_edges = [(i, j) for i, j, _ in raw_scored_local]
        j78_local_edges = [(i, j) for i, j, _ in j78_acc_local]
        j78_rej_local_edges = [(i, j) for i, j, _ in j78_rej_local]

        # Apply role veto on the live numeric matrix only.
        acc_local, veto_local = filter_by_opposite_sign(j78_local_edges, x_live, axis, center)
        so_acc_local, so_veto_local = filter_by_opposite_sign(raw_local_edges, x_live, axis, center)

        def _map_edges(edge_list):
            return _normalize_edges((live_ids[i], live_ids[j]) for i, j in edge_list)

        raw_edges = _map_edges(raw_local_edges)
        j78_edges = _map_edges(j78_local_edges)
        j78_rej_edges = _map_edges(j78_rej_local_edges)
        acc_edges = _map_edges(acc_local)
        veto_edges = _map_edges(veto_local)
        so_acc_edges = _map_edges(so_acc_local)
        so_veto_edges = _map_edges(so_veto_local)

        used = [idx for e in acc_edges for idx in e]
        assert len(used) == len(set(used)), f"duplicate vertex in trial {deleted_id}"
        assert deleted_id not in used, f"deleted id appeared in trial {deleted_id}"

        raw_true, raw_false = _count_tf(raw_edges)
        j78_true, j78_false = _count_tf(j78_edges)
        true_edges = [e for e in acc_edges if countries[e[0]] == countries[e[1]]]
        false_edges = [e for e in acc_edges if countries[e[0]] != countries[e[1]]]
        orphan_edge = next((e for e in acc_edges if orphan_id in e), None)
        orphan_matched = orphan_edge is not None
        unaffected_false = [e for e in false_edges if orphan_id not in e]

        so_true, so_false = _count_tf(so_acc_edges)
        so_orphan_matched = any(orphan_id in e for e in so_acc_edges)

        total_true += len(true_edges)
        total_false += len(false_edges)
        j78_total_true += j78_true
        j78_total_false += j78_false
        raw_total_true += raw_true
        raw_total_false += raw_false
        so_total_true += so_true
        so_total_false += so_false
        orphans_matched += int(orphan_matched)
        so_orphans_matched += int(so_orphan_matched)
        unaffected_false_total += len(unaffected_false)

        trial = dict(
            deleted_id=int(deleted_id),
            deleted_country=c,
            deleted_is_capital=bool(is_capital[deleted_id]),
            orphan_id=int(orphan_id),
            raw_edges=len(raw_edges),
            raw_true_matches=raw_true,
            raw_false_edges=raw_false,
            j78_accepted_edges=len(j78_edges),
            j78_true_matches=j78_true,
            j78_false_edges=j78_false,
            accepted_edges=len(acc_edges),
            vetoed_edges=len(veto_edges),
            true_matches=len(true_edges),
            false_edges=len(false_edges),
            orphan_matched=bool(orphan_matched),
            orphan_edge=orphan_edge,
            unaffected_false_edges=len(unaffected_false),
            coverage=round(len(true_edges) / n_pairs_remaining, 6) if n_pairs_remaining > 0 else 0.0,
            sign_only_accepted_edges=len(so_acc_edges),
            sign_only_vetoed_edges=len(so_veto_edges),
            sign_only_true_matches=so_true,
            sign_only_false_edges=so_false,
            sign_only_orphan_matched=bool(so_orphan_matched),
            edges=acc_edges,
            vetoed_edge_list=veto_edges,
            false_edge_list=false_edges,
            j78_edge_list=j78_edges,
            j78_rejected_edge_list=j78_rej_edges,
            sign_only_edge_list=so_acc_edges,
            sign_only_vetoed_edge_list=so_veto_edges,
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

    so_true_counts = [t["sign_only_true_matches"] for t in trials]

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
            j78_accepted_edges=len(full_j78_edges),
            j78_true_pairs=full_j78_true,
            j78_false_edges=full_j78_false,
            accepted_edges=len(full_acc),
            vetoed_edges=len(full_vetoed),
            accepted_true_pairs=full_acc_true,
            accepted_false_edges=full_acc_false,
            coverage=round(full_acc_true / n_pairs_total, 6) if n_pairs_total > 0 else 0.0,
            sign_only_accepted_edges=len(full_sign_only_acc),
            sign_only_vetoed_edges=len(full_sign_only_vetoed),
            sign_only_true_pairs=full_so_true,
            sign_only_false_edges=full_so_false,
            raw_edges=full_raw_edges,
            j78_edge_list=full_j78_edges,
            j78_rejected_edge_list=full_j78_rej_edges,
            accepted_edge_list=full_acc,
            vetoed_edge_list=full_vetoed,
            sign_only_edge_list=full_sign_only_acc,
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
            j78_total_true_matches=int(j78_total_true),
            j78_total_false_edges=int(j78_total_false),
            raw_j77_total_true_matches=int(raw_total_true),
            raw_j77_total_false_edges=int(raw_total_false),
            true_matches_delta_vs_j78=int(total_true - j78_total_true),
            false_edges_delta_vs_j78=int(total_false - j78_total_false),
            true_matches_delta_vs_raw_j77=int(total_true - raw_total_true),
        ),
        sign_only_summary=dict(
            total_true_matches=int(so_total_true),
            total_false_edges=int(so_total_false),
            orphans_matched=int(so_orphans_matched),
            orphans_refused=int(n - so_orphans_matched),
            min_true_matches=int(min(so_true_counts)),
            median_true_matches=float(np.median(so_true_counts)),
            max_true_matches=int(max(so_true_counts)),
        ),
        gates=dict(passed=all(checks.values()), checks=checks),
        trials=trials,
        failures=failures,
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

    j77 = json.loads(J77_RESULTS_PATH.read_text())
    assert actual_sha == j77["export_file_sha256"], "cache sha256 mismatch vs J77"

    j78 = json.loads(J78_RESULTS_PATH.read_text())
    assert actual_sha == j78["export_file_sha256"], "cache sha256 mismatch vs J78"

    # Build train pool (seed 75) and freeze J78 threshold + J75 axis BEFORE eval.
    x_train, tr_countries, _ = orphan_margin._build_shuffled_pool(
        train_pairs, all_prompt_vecs, TRAIN_SEED
    )
    assert x_train.shape[0] == 80
    calibration = orphan_margin.calibrate(
        x_train, tr_countries, matcher=blind_eval.reciprocal_nn_match
    )
    threshold = calibration["threshold"]
    axis_info = fit_anonymous_role_axis(x_train)
    axis = axis_info.pop("axis")
    center = axis_info["center"]

    # Build eval pool (seed 76) and evaluate with frozen threshold, axis, and center.
    x_eval, ev_countries, ev_is_cap = orphan_margin._build_shuffled_pool(
        eval_pairs, all_prompt_vecs, EVAL_SEED
    )
    assert x_eval.shape[0] == 92
    result = evaluate(
        x_eval,
        ev_countries,
        ev_is_cap,
        threshold=threshold,
        axis=axis,
        center=center,
        matcher=blind_eval.reciprocal_nn_match,
        full_j76_edges=j76_rec_edges,
    )

    # Audit against J77 and J78 only after all predictions are frozen.
    checks = result["gates"]["checks"]
    checks["raw_j77_edges_reproduced"] = all(
        t["deleted_id"] == ref["deleted_id"]
        and sorted(t["j78_edge_list"] + t["j78_rejected_edge_list"]) == sorted(ref["edges"])
        for t, ref in zip(result["trials"], j77["trials"], strict=True)
    )
    checks["j78_edges_reproduced"] = all(
        t["deleted_id"] == ref["deleted_id"]
        and sorted(t["j78_edge_list"]) == sorted(ref["edges"])
        for t, ref in zip(result["trials"], j78["trials"], strict=True)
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
        threshold=float(threshold),
        margin_acceptance_rule="score > threshold (strict)",
        veto_rule="strictly opposite signs after centering at train median (zero rejected)",
        min_true_matches_gate=MIN_TRUE_MATCHES,
        calibration=dict(
            n_train_vectors=calibration["n_train_vectors"],
            n_calibration_matrices=calibration["n_calibration_matrices"],
            n_true_edges_seen=calibration["n_true_edges_seen"],
            n_false_edges_seen=calibration["n_false_edges_seen"],
            threshold=float(threshold),
        ),
        anonymous_axis=axis_info,
        **result,
    )

    out_path = ROOT / "notes/results/role-veto.json"
    out_path.write_text(json.dumps(report, separators=(",", ":"), ensure_ascii=False) + "\n")
    size_bytes = out_path.stat().st_size

    print(
        f"device={report['device']} passed={report['gates']['passed']} "
        f"threshold={threshold:.6f} center={center:.6f} json_bytes={size_bytes}"
    )
    print("sha256:", report["export_file_sha256"])
    print("anonymous_axis:", json.dumps({k: v for k, v in axis_info.items() if k != "greedy_pairs"}))
    print("full_eval:", json.dumps({k: v for k, v in result["full_eval"].items() if not isinstance(v, list)}))
    print("summary:", json.dumps(result["summary"]))
    print("sign_only_summary:", json.dumps(result["sign_only_summary"]))
    print("gates:", result["gates"]["checks"])
    print("failures:", len(result["failures"]))


if __name__ == "__main__":
    main()
