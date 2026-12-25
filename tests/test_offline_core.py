import inspect
import json
from pathlib import Path

import numpy as np

from experiments import offline_core, own_reads
from jepa_play import navigator as nav
from tools.ro02_probe.fresh import FRESH
from tools.ro02_probe.probe import PAIRS
from tools.ro02_probe.rows import DEMONYMS

ROOT = Path(__file__).resolve().parents[1]


def _training():
    return [[*pair.split(), adj] for pair, adj in zip(PAIRS, DEMONYMS, strict=True)]


def _fresh():
    return [row.split()[:3] for row in FRESH]


def test_disjoint_names():
    train_names = {w for row in _training() for w in row}
    fresh_names = {w for row in _fresh() for w in row}
    assert not (train_names & fresh_names)


def test_planner_takes_no_answer_key():
    sig = inspect.signature(own_reads.plan_sequence)
    assert set(sig.parameters.keys()) == {
        "navigator", "start_state", "goal_state", "missing_state", "depth", "threshold"
    }
    ex_sig = inspect.signature(offline_core.choose_exemplar)
    assert set(ex_sig.parameters.keys()) == {"source_name", "dst_col", "training"}


def test_disconnected_no_connectivity_and_exact_vocab():
    training = _training()
    fresh = _fresh()
    perm = np.random.default_rng(offline_core.SEED).permutation(4)
    obs = own_reads.build_training_observations(training, perm, seed=offline_core.SEED)
    navigator, _, unique_sigs, _, missing_state = own_reads.fit_anonymous_navigator(
        obs, seed=offline_core.SEED, width=own_reads.WIDTH, ridge=own_reads.RIDGE
    )
    familiar = offline_core.fit_local_familiar(training, perm)
    est_local, local_vocab, _ = offline_core.make_local_state_estimator(familiar, unique_sigs)

    # Disconnected mode must abstain on all 330 unseen FRESH queries with 0 external/local reads.
    res = offline_core.run_mode(
        navigator, missing_state, familiar, local_vocab, est_local,
        training, fresh, external_lookup=None, centered_vectors=None, centroids=None, depth=2,
    )
    assert res["summary"]["abstain"] == 330
    assert res["summary"]["local_reads"] == 0
    assert res["summary"]["external_reads"] == 0


def test_fake_lookup_spy_no_off_plan_reads():
    training = _training()
    perm = np.random.default_rng(offline_core.SEED).permutation(4)
    obs = own_reads.build_training_observations(training, perm, seed=offline_core.SEED)
    navigator, _, unique_sigs, _, missing_state = own_reads.fit_anonymous_navigator(
        obs, seed=offline_core.SEED, width=own_reads.WIDTH, ridge=own_reads.RIDGE
    )
    familiar = offline_core.fit_local_familiar(training, perm)
    est_local, local_vocab, _ = offline_core.make_local_state_estimator(familiar, unique_sigs)

    spy_calls = []

    def spy_lookup(action, entity):
        spy_calls.append((int(action), entity))
        return None

    # On familiar triples, external spy must NEVER be called.
    res = offline_core.run_mode(
        navigator, missing_state, familiar, local_vocab, est_local,
        training, training[:3], external_lookup=spy_lookup,
        centered_vectors=None, centroids=None, depth=2,
    )
    assert len(spy_calls) == 0
    assert res["summary"]["external_reads"] == 0
    assert res["summary"]["no_off_plan_reads"] is True

    # Identical local parameters check: re-fitting with same inputs is deterministic.
    familiar2 = offline_core.fit_local_familiar(training, perm)
    np.testing.assert_array_equal(familiar.weights, familiar2.weights)
    np.testing.assert_array_equal(familiar.vectors, familiar2.vectors)
    assert familiar.words == familiar2.words


def test_saved_trace_independent_recount():
    report_path = ROOT / "notes/results/offline-core.json"
    if not report_path.exists():
        return
    report = json.loads(report_path.read_text())
    training = _training()
    fresh = _fresh()

    mode_rows = {
        "local_familiar": training,
        "local_familiar_depth1": training,
        "local_fresh": fresh,
        "connected_clean_familiar": training,
        "connected_clean_fresh": fresh,
        "connected_rotated_checked_fresh": fresh,
        "connected_rotated_unguarded_fresh": fresh,
    }
    for mode, rows in mode_rows.items():
        recs = report["traces"][mode]
        summary = report["summaries"][mode]
        assert len(recs) == len(rows) * 6
        correct = abstain = silent_wrong = 0
        two_hop_ok = adj_abs = unaff_ok = 0
        for r in recs:
            t_idx, src, dst, _, _, _, _, plan, l_calls, e_calls, ans, exp, out = r
            assert exp == rows[t_idx][dst]
            assert offline_core.verify_external_trace(plan, l_calls, e_calls, rows[t_idx][src])
            if ans is None:
                abstain += 1
                assert out == "abstain"
            elif nav.key(ans) == nav.key(exp):
                correct += 1
                assert out == "correct"
            else:
                silent_wrong += 1
                assert out == "silent_wrong"
            if (src, dst) in offline_core.TWO_HOP:
                two_hop_ok += int(out == "correct")
            if (src, dst) in offline_core.ADJ_PAIRS:
                adj_abs += int(out == "abstain")
            if (src, dst) in offline_core.UNAFFECTED_PAIRS:
                unaff_ok += int(out == "correct")
        assert correct == summary["correct"]
        assert abstain == summary["abstain"]
        assert silent_wrong == summary["silent_wrong"]
        assert two_hop_ok == summary["two_hop_correct"]
        assert adj_abs == summary["adj_abstain"]
        assert unaff_ok == summary["unaff_correct"]
    assert report["gates"]["passed"] is True


def test_saved_gates_and_coverage():
    from itertools import permutations
    report = json.loads((ROOT / "notes/results/offline-core.json").read_text())
    for name, records in report["traces"].items():
        n = 40 if "familiar" in name else 55
        assert [tuple(r[:3]) for r in records] == [
            (i, a, b) for i in range(n) for a, b in permutations(range(3), 2)]
        for row in records:
            calls = row[8] + row[9]
            assert row[10] == (calls[-1][-1] if calls else None)
            if name.startswith("local") or "familiar" in name:
                assert not row[9]
            if "fresh" in name:
                assert not row[8]
        if "unguarded" not in name:
            assert all(r[-1] != "silent_wrong" for r in records)
    t = report["traces"]
    assert t["local_familiar"] == t["connected_clean_familiar"]
    assert all(r[10] is None for r in t["local_fresh"])
    s = report["summaries"]
    assert s["local_familiar"]["correct"] >= 230
    assert s["local_familiar"]["two_hop_correct"] >= 75
    assert s["local_familiar_depth1"]["two_hop_correct"] == 0
    assert s["connected_clean_fresh"]["correct"] >= 255
    assert s["connected_rotated_checked_fresh"]["adj_abstain"] == 220
    assert s["connected_rotated_checked_fresh"]["unaff_correct"] >= 90
    assert s["connected_rotated_unguarded_fresh"]["silent_wrong"] >= 180
    assert report["local_signature_probes_count"] == 4 * (3 * 240 * 2 + 4 * 330)
