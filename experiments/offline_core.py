"""One example-driven navigator across disconnected local and connected modes (J24).

Fits J23 anonymous navigator (seed 23, width 16, ridge 1e-4) and local
associative recall (nav.fit_familiar style: width 256, ridge 1e-4, threshold 0.75)
ONCE on the 40 training triples using scrambled action IDs only.

Tests:
- Disconnected local recall on 40 familiar triples (240 queries, depth 2 & depth 1)
- Disconnected local recall on 55 FRESH triples (330 queries, must all abstain)
- Connected J22 CheckedMemory (clean & rotated) on familiar and FRESH
- Connected unguarded Memory (rotated) control on FRESH

No UI, no teacher, no tuning, no original action IDs exposed to the learner.
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments import edge_check, multitoken, own_reads
from jepa_play import navigator as nav
from tools.ro02_probe.probe import PAIRS
from tools.ro02_probe.rows import DEMONYMS

ROOT = Path(__file__).resolve().parents[1]
SEED = 23
EXTRA_SEED = 24
LOCAL_WIDTH = 256
LOCAL_RIDGE = 1e-4
LOCAL_THRESHOLD = 0.75
PAIRS_6 = own_reads.PAIRS_6
TWO_HOP = own_reads.TWO_HOP
ADJ_PAIRS = {(0, 2), (2, 0), (1, 2), (2, 1)}
UNAFFECTED_PAIRS = {(0, 1), (1, 0)}


def fit_local_familiar(training, perm, width=LOCAL_WIDTH, ridge=LOCAL_RIDGE, threshold=LOCAL_THRESHOLD):
    """Fit associative weights in scrambled action order (same math as nav.fit_familiar)."""
    words = sorted({w for row in training for w in row})
    vectors = np.stack([nav.name_code(w, width) for w in words])
    env_lookup = own_reads.make_opaque_env(nav.Memory(training), perm)
    n_actions = len(perm)
    targets = np.stack([
        [
            nav.name_code(val, width) if (val := env_lookup(a, w)) is not None
            else np.zeros(width, np.float32)
            for w in words
        ]
        for a in range(n_actions)
    ])
    x = jnp.asarray(vectors)
    inverse = jnp.linalg.solve(x @ x.T + ridge * jnp.eye(len(x), dtype=jnp.float32), x)
    weights = np.asarray(inverse.T @ jnp.asarray(targets))
    return nav.Familiar(weights=weights, words=words, vectors=vectors, threshold=threshold)


def probe_local_signature(familiar, word, n_actions=4):
    """Probe scrambled local actions for an exact-vocab word; return sorted success ops."""
    if word not in familiar.words:
        return None
    hits = []
    for action in range(n_actions):
        if familiar.lookup(action, word) is not None:
            hits.append(int(action))
    return tuple(hits)


def make_local_state_estimator(familiar, unique_sigs, n_actions=4):
    """Return (estimate_fn, vocab_set, sig_probes) using only local recall + J23 signatures."""
    vocab = set(familiar.words)
    sig_to_state = {tuple(sig): idx for idx, sig in enumerate(unique_sigs)}
    sig_probes = {"calls": 0}

    def estimate_local(word):
        if word not in vocab:
            return None
        sig_probes["calls"] += n_actions
        sig = probe_local_signature(familiar, word, n_actions=n_actions)
        return sig_to_state.get(sig)

    return estimate_local, vocab, sig_probes


def choose_exemplar(source_name, dst_col, training):
    """Use first training triple exemplar; if source is in first triple, use second."""
    first_names = set(training[0])
    if source_name in first_names:
        return training[1][dst_col]
    return training[0][dst_col]


def execute_hybrid(local_familiar, local_vocab, external_lookup, source_name, plan):
    """Execute plan using local recall for known words, external only for unknown names."""
    if not plan:
        return None, [], []
    local_calls = []
    external_calls = []
    current = source_name
    for action in plan[:2]:
        if current in local_vocab:
            returned = local_familiar.lookup(action, current)
            local_calls.append([int(action), current, returned])
            if returned is None:
                return None, local_calls, external_calls
            current = returned
        else:
            if external_lookup is None:
                return None, local_calls, external_calls
            returned = external_lookup(action, current)
            external_calls.append([int(action), current, returned])
            if returned is None:
                return None, local_calls, external_calls
            current = returned
    return current, local_calls, external_calls


def verify_external_trace(plan, local_calls, external_calls, source_name):
    """Verify combined calls follow plan strictly with no off-plan external reads."""
    if not plan:
        return len(local_calls) == 0 and len(external_calls) == 0
    combined = local_calls + external_calls
    if len(combined) > min(2, len(plan)):
        return False
    expected_key = source_name
    for i, (action, key, returned) in enumerate(combined):
        if int(action) != int(plan[i]) or key != expected_key:
            return False
        if returned is None:
            return i == len(combined) - 1
        expected_key = returned
    return len(combined) == len(plan)


def run_mode(
    navigator,
    missing_state,
    local_familiar,
    local_vocab,
    estimate_local,
    training,
    rows,
    *,
    external_lookup=None,
    centered_vectors=None,
    centroids=None,
    depth=2,
):
    """Run one evaluation mode. Disconnected modes pass external_lookup=None and no vectors."""
    records = []
    correct = abstain = silent_wrong = 0
    two_hop_correct = two_hop_total = 0
    adj_abstain = adj_total = 0
    unaff_correct = unaff_total = 0
    total_local_reads = total_external_reads = 0
    all_traces_valid = True

    for triple_idx, triple in enumerate(rows):
        for src, dst in PAIRS_6:
            source_name = triple[src]
            exemplar_name = choose_exemplar(source_name, dst, training)

            s_hat = estimate_local(source_name)
            if source_name not in local_vocab and external_lookup is not None and centered_vectors is not None:
                s_hat = own_reads.estimate_state(source_name, centered_vectors, centroids)

            g_hat = estimate_local(exemplar_name)
            if exemplar_name not in local_vocab and external_lookup is not None and centered_vectors is not None:
                g_hat = own_reads.estimate_state(exemplar_name, centered_vectors, centroids)

            plan = own_reads.plan_sequence(navigator, s_hat, g_hat, missing_state, depth=depth)
            answer, local_calls, external_calls = execute_hybrid(
                local_familiar, local_vocab, external_lookup, source_name, plan
            )
            ok_trace = verify_external_trace(plan, local_calls, external_calls, source_name)
            all_traces_valid = all_traces_valid and ok_trace

            expected = triple[dst]
            if answer is None:
                outcome = "abstain"
                abstain += 1
            elif nav.key(answer) == nav.key(expected):
                outcome = "correct"
                correct += 1
            else:
                outcome = "silent_wrong"
                silent_wrong += 1

            is_two_hop = (src, dst) in TWO_HOP
            if is_two_hop:
                two_hop_total += 1
                two_hop_correct += int(outcome == "correct")
            if (src, dst) in ADJ_PAIRS:
                adj_total += 1
                adj_abstain += int(outcome == "abstain")
            if (src, dst) in UNAFFECTED_PAIRS:
                unaff_total += 1
                unaff_correct += int(outcome == "correct")

            total_local_reads += len(local_calls)
            total_external_reads += len(external_calls)

            records.append([
                triple_idx, src, dst, source_name, exemplar_name,
                s_hat, g_hat, list(plan) if plan is not None else None,
                local_calls, external_calls, answer, expected, outcome,
            ])

    return dict(
        summary=dict(
            total=len(records),
            correct=correct,
            abstain=abstain,
            silent_wrong=silent_wrong,
            two_hop_total=two_hop_total,
            two_hop_correct=two_hop_correct,
            adj_total=adj_total,
            adj_abstain=adj_abstain,
            unaff_total=unaff_total,
            unaff_correct=unaff_correct,
            local_reads=total_local_reads,
            external_reads=total_external_reads,
            no_off_plan_reads=all_traces_valid,
        ),
        records=records,
    )


def check_gates(summaries, records):
    lf = summaries["local_familiar"]
    lf1 = summaries["local_familiar_depth1"]
    lfr = summaries["local_fresh"]
    ccf = summaries["connected_clean_familiar"]
    ccfr = summaries["connected_clean_fresh"]
    crch = summaries["connected_rotated_checked_fresh"]
    crung = summaries["connected_rotated_unguarded_fresh"]

    same_fam_answers = [r[10] for r in records["local_familiar"]] == [
        r[10] for r in records["connected_clean_familiar"]
    ]
    gates = dict(
        local_familiar_correct_ge_230=lf["correct"] >= 230,
        local_familiar_two_hop_ge_75=lf["two_hop_correct"] >= 75,
        local_familiar_zero_silent_wrong=lf["silent_wrong"] == 0,
        connected_familiar_matches_local=same_fam_answers,
        connected_familiar_zero_external_reads=ccf["external_reads"] == 0,
        depth1_local_zero_two_hop=lf1["two_hop_correct"] == 0,
        local_fresh_all_330_abstain=lfr["abstain"] == 330,
        connected_clean_fresh_ge_255=ccfr["correct"] >= 255,
        connected_clean_fresh_zero_silent_wrong=ccfr["silent_wrong"] == 0,
        connected_rotated_checked_zero_silent_wrong=crch["silent_wrong"] == 0,
        connected_rotated_checked_adj_all_220_abstain=crch["adj_abstain"] == 220,
        connected_rotated_checked_unaff_ge_90=crch["unaff_correct"] >= 90,
        connected_rotated_unguarded_ge_180_silent_wrong=crung["silent_wrong"] >= 180,
        no_off_plan_reads=all(s["no_off_plan_reads"] for s in summaries.values()),
    )
    gates["passed"] = all(gates.values())
    return gates


def compact_json_dumps(report):
    lines = ["{"]
    items = list(report.items())
    for i, (k, v) in enumerate(items):
        comma = "," if i < len(items) - 1 else ""
        if k == "traces":
            lines.append('  "traces": {')
            t_items = list(v.items())
            for ti, (tk, tv) in enumerate(t_items):
                tcomma = "," if ti < len(t_items) - 1 else ""
                lines.append(f'    "{tk}": [')
                for j, row in enumerate(tv):
                    rcomma = "," if j < len(tv) - 1 else ""
                    lines.append(f"      {json.dumps(row, ensure_ascii=False)}{rcomma}")
                lines.append(f"    ]{tcomma}")
            lines.append(f"  }}{comma}")
        else:
            lines.append(f'  "{k}": {json.dumps(v, ensure_ascii=False)}{comma}')
    lines.append("}")
    return "\n".join(lines) + "\n"


def write_markdown(report, path):
    g = report["gates"]
    s = report["summaries"]
    lines = [
        "# Offline core across disconnected and connected modes (J24)",
        "",
        "Same fitted J23 anonymous navigator (`seed=23`, `width=16`, `ridge=1e-4`,",
        "`threshold=0.1`, `depth<=2`) and local associative recall (`width=256`,",
        "`ridge=1e-4`, `threshold=0.75`) evaluated with external memory off and on.",
        "Teacher is off in all modes. Original action IDs stay inside the environment adapter.",
        "",
        f"- **Device:** {report['device']}",
        f"- **Perm (scrambled IDs):** `{report['perm_scrambled_ids']}`",
        f"- **Overall pass:** `{g['passed']}`",
        "",
        "## Large tables required when connected",
        "",
        "- **Disconnected modes:** none (only local `Familiar` weights/decoder vocab + J23 `Navigator`).",
        "- **Connected modes (unknown names only):**",
        "  - `name-context/names.npz` contextual vectors + training state centroids (J23 state estimation).",
        "  - Static Glimmer token vectors via `multitoken.data` (J22 `CheckedMemory` adjective verification).",
        "  - Atlas fact table (`notes/results/atlas-facts.json`, clean or +1 rotated).",
        "",
        "## Summary",
        "",
        "| Mode | Correct | Abstain | Silent wrong | 2-hop | Adj abstain | Unaff correct | Local reads | External reads |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, c in s.items():
        lines.append(
            f"| {mode} | {c['correct']}/{c['total']} | {c['abstain']}/{c['total']} "
            f"| {c['silent_wrong']}/{c['total']} | {c['two_hop_correct']}/{c['two_hop_total']} "
            f"| {c['adj_abstain']}/{c['adj_total']} | {c['unaff_correct']}/{c['unaff_total']} "
            f"| {c['local_reads']} | {c['external_reads']} |"
        )
    lines.extend(["", "## Gates", ""])
    for k, v in g.items():
        lines.append(f"- `{k}`: `{v}`")
    lines.extend([
        "",
        f"Local execution counts exclude {report['local_signature_probes_count']} extra local lookups across all modes. "
        "Each in-vocabulary input and goal example probes four operations afresh. No per-name state cache is used.",
        "",
        "## Limits",
        "",
        "- Connected verification checks country/adjective edges only; no checking of capital edges is claimed.",
        "- Familiar triples were seen as one-hop facts during training (never trained on 2-hop).",
        "- Abstentions from `CheckedMemory` are conservative rejections (not mutual top-1), not proofs of falsehood.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.offline_core --data-root .data",
        "OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_offline_core.py",
        "```",
        "",
    ])
    path.write_text("\n".join(lines))


def run(data_root):
    training = [[*pair.split(), adj] for pair, adj in zip(PAIRS, DEMONYMS, strict=True)]
    from tools.ro02_probe.fresh import FRESH

    fresh_rows = [row.split()[:3] for row in FRESH]

    train_names = sorted({w for row in training for w in row})
    fresh_names = sorted({w for row in fresh_rows for w in row})
    assert len(training) == 40
    assert len(fresh_rows) == 55
    assert not (set(train_names) & set(fresh_names)), "train and FRESH names must be disjoint"

    perm = np.random.default_rng(SEED).permutation(4)
    observations = own_reads.build_training_observations(training, perm, seed=SEED)
    navigator, name_to_state, unique_sigs, actions, missing_state = (
        own_reads.fit_anonymous_navigator(observations, seed=SEED, width=own_reads.WIDTH, ridge=own_reads.RIDGE)
    )
    local_familiar = fit_local_familiar(
        training, perm, width=LOCAL_WIDTH, ridge=LOCAL_RIDGE, threshold=LOCAL_THRESHOLD
    )
    estimate_local, local_vocab, sig_probes = make_local_state_estimator(
        local_familiar, unique_sigs, n_actions=len(perm)
    )

    params = (navigator.maps, navigator.codes, local_familiar.weights, local_familiar.vectors)
    before = [np.asarray(x).copy() for x in params]
    # Disconnected modes receive NO external object, vectors, test vocab, or facts.
    m_lf = run_mode(
        navigator, missing_state, local_familiar, local_vocab, estimate_local,
        training, training, external_lookup=None, centered_vectors=None, centroids=None, depth=2,
    )
    m_lf1 = run_mode(
        navigator, missing_state, local_familiar, local_vocab, estimate_local,
        training, training, external_lookup=None, centered_vectors=None, centroids=None, depth=1,
    )
    m_lfr = run_mode(
        navigator, missing_state, local_familiar, local_vocab, estimate_local,
        training, fresh_rows, external_lookup=None, centered_vectors=None, centroids=None, depth=2,
    )

    # Connected modes load external tables only for unknown names & J22 edge checking.
    facts = json.loads((ROOT / "notes/results/atlas-facts.json").read_text())
    assert len(facts) == 55
    context_raw = own_reads.load_context_vectors(data_root / "name-context" / "names.npz")
    centered_vectors = own_reads.center_on_names(context_raw, train_names)
    centroids = own_reads.build_state_centroids(centered_vectors, name_to_state, missing_state)

    pieces, vectors, *_ = multitoken.data(data_root)
    glimmer_table = multitoken.pool(pieces, vectors, multi=False)
    conditions = edge_check.make_conditions(facts, seed=edge_check.SEED)
    clean_facts, _ = conditions["clean"]
    rotated_facts, _ = conditions["rotated"]

    clean_checked_lookup = own_reads.make_opaque_env(
        edge_check.CheckedMemory(clean_facts, glimmer_table), perm
    )
    rotated_checked_lookup = own_reads.make_opaque_env(
        edge_check.CheckedMemory(rotated_facts, glimmer_table), perm
    )
    rotated_unguarded_lookup = own_reads.make_opaque_env(nav.Memory(rotated_facts), perm)

    m_ccf = run_mode(
        navigator, missing_state, local_familiar, local_vocab, estimate_local,
        training, training, external_lookup=clean_checked_lookup,
        centered_vectors=centered_vectors, centroids=centroids, depth=2,
    )
    m_ccfr = run_mode(
        navigator, missing_state, local_familiar, local_vocab, estimate_local,
        training, fresh_rows, external_lookup=clean_checked_lookup,
        centered_vectors=centered_vectors, centroids=centroids, depth=2,
    )
    m_crch = run_mode(
        navigator, missing_state, local_familiar, local_vocab, estimate_local,
        training, fresh_rows, external_lookup=rotated_checked_lookup,
        centered_vectors=centered_vectors, centroids=centroids, depth=2,
    )
    m_crung = run_mode(
        navigator, missing_state, local_familiar, local_vocab, estimate_local,
        training, fresh_rows, external_lookup=rotated_unguarded_lookup,
        centered_vectors=centered_vectors, centroids=centroids, depth=2,
    )

    for original, current in zip(before, params, strict=True):
        np.testing.assert_array_equal(original, current)
    all_modes = {
        "local_familiar": m_lf,
        "local_familiar_depth1": m_lf1,
        "local_fresh": m_lfr,
        "connected_clean_familiar": m_ccf,
        "connected_clean_fresh": m_ccfr,
        "connected_rotated_checked_fresh": m_crch,
        "connected_rotated_unguarded_fresh": m_crung,
    }
    summaries = {k: v["summary"] for k, v in all_modes.items()}
    traces = {k: v["records"] for k, v in all_modes.items()}
    gates = check_gates(summaries, traces)

    return dict(
        seed=SEED,
        extra_seed=EXTRA_SEED,
        width=own_reads.WIDTH,
        ridge=own_reads.RIDGE,
        threshold=own_reads.THRESHOLD,
        local_width=LOCAL_WIDTH,
        local_ridge=LOCAL_RIDGE,
        local_threshold=LOCAL_THRESHOLD,
        device=jax.devices()[0].device_kind,
        teacher="off",
        perm_scrambled_ids=[int(x) for x in perm],
        anonymous_signatures=[list(s) for s in unique_sigs],
        local_vocab_size=len(local_vocab),
        local_signature_probes_count=sig_probes["calls"],
        goal="shortest non-empty predicted path to inferred exemplar state within 0.1, depth <= 2",
        connected_external_tables=[
            "name-context/names.npz (contextual vectors + training centroids, unknown names only)",
            "Glimmer static token vectors via multitoken.data (J22 CheckedMemory adjective edges only)",
            "notes/results/atlas-facts.json (clean or +1 rotated)",
        ],
        gates=gates,
        summaries=summaries,
        trace_schema=[
            "triple_idx", "src", "dst", "source_name", "exemplar_name",
            "s_hat", "g_hat", "plan", "local_calls", "external_calls",
            "answer", "expected", "outcome",
        ],
        traces=traces,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(".data"))
    args = parser.parse_args()
    report = run(args.data_root)
    out_json = ROOT / "notes/results/offline-core.json"
    out_md = ROOT / "notes/results/offline-core.md"
    out_json.write_text(compact_json_dumps(report))
    write_markdown(report, out_md)
    print(f"device={report['device']} passed={report['gates']['passed']} perm={report['perm_scrambled_ids']}")
    print("gates:", {k: v for k, v in report["gates"].items() if k != "passed"})
    for mode, stats in report["summaries"].items():
        print(mode, stats)


if __name__ == "__main__":
    main()
