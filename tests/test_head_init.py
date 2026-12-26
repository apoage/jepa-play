"""Independent verification and replay tests for J250 head-init."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import action_values as av
from experiments import goal_rollout as gr
from experiments import head_init as hi
from experiments import two_relations as tr


def _indep_labels(clauses: np.ndarray, starts: np.ndarray, goals: np.ndarray) -> np.ndarray:
    n = len(starts)
    out = np.zeros((n, len(hi.HORIZONS), 2), dtype=bool)
    for i in range(n):
        succ = gr.parse_graph_tokens(clauses[i])
        s = int(starts[i])
        g = int(goals[i])
        for h_idx, h in enumerate(hi.HORIZONS):
            for code in range(1 << h):
                cur = s
                first = (code >> (h - 1)) & 1
                for k in range(h):
                    bit = (code >> (h - 1 - k)) & 1
                    cur = succ[bit][cur]
                if cur == g:
                    out[i, h_idx, first] = True
    return out


def test_b64_roundtrip():
    arr = np.array([[[0.0, 0.5], [1.0, 0.25]]], dtype=np.float32)
    enc = hi.encode_f32_b64(arr)
    dec = hi.decode_f32_b64(enc, arr.shape)
    assert dec.dtype == np.float32
    np.testing.assert_array_equal(arr, dec)


def test_classify_boundary_cases():
    def _mk(exact, rv, empty, pos_rec):
        by_h = {
            f"h{h}": dict(
                denominators=dict(total_queries=100, reachable=50, unreachable=50, positive_bits=60),
                exact_set_correct=int(round(100 * exact)),
                exact_set_acc=exact,
                reachable_chosen_valid=int(round(50 * rv)),
                reachable_chosen_valid_rate=rv,
                positive_bit_tp=int(round(60 * pos_rec)),
                positive_bit_recall=pos_rec,
                unreachable_specific=50,
                unreachable_specificity=1.0,
                empty_count=int(round(100 * empty)),
                empty_rate=empty,
            )
            for h in hi.HORIZONS
        }
        return dict(
            by_horizon=by_h,
            pooled=dict(
                total_queries=300,
                empty_count=int(round(300 * empty)),
                empty_rate=empty,
                positive_bits=180,
                positive_bit_tp=int(round(180 * pos_rec)),
                positive_bit_recall=pos_rec,
            ),
        )

    assert hi.classify_run(_mk(0.95, 0.95, 0.2, 0.95)) == "learned"
    assert hi.classify_run(_mk(0.9499, 0.95, 0.2, 0.95)) == "mixed"
    assert hi.classify_run(_mk(0.95, 0.9499, 0.2, 0.95)) == "mixed"
    assert hi.classify_run(_mk(0.2, 0.0, 0.99, 0.01)) == "collapsed"
    assert hi.classify_run(_mk(0.2, 0.0, 0.9899, 0.01)) == "mixed"
    assert hi.classify_run(_mk(0.2, 0.0, 0.99, 0.0101)) == "mixed"


def test_gates_logic():
    def _mk_runs(mapping):
        return [
            dict(world_seed=w, init_seed=i, classification=mapping[(w, i)])
            for w in hi.WORLD_SEEDS
            for i in hi.INIT_SEEDS
        ]

    pass_map = {
        (w, i): ("learned" if i == 286 else "collapsed")
        for w in hi.WORLD_SEEDS
        for i in hi.INIT_SEEDS
    }
    assert hi.evaluate_gates(_mk_runs(pass_map))["status"] == "PASS"

    fail_map = dict(pass_map)
    fail_map[(284, 286)] = "collapsed"
    assert hi.evaluate_gates(_mk_runs(fail_map))["status"] == "FAIL"

    inc_map = dict(pass_map)
    inc_map[(286, 286)] = "mixed"
    assert hi.evaluate_gates(_mk_runs(inc_map))["status"] == "INCONCLUSIVE"


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_scored_report_replay(suffix):
    path = Path(f"notes/results/head-init{suffix}.json")
    assert path.exists(), "Run experiments.head_init first"
    payload = json.loads(path.read_text())
    assert payload["config"] == hi.CONFIG
    assert payload["config_sha256"] == hashlib.sha256(
        json.dumps(hi.CONFIG, sort_keys=True).encode()
    ).hexdigest()

    pairs = [(r["world_seed"], r["init_seed"]) for r in payload["runs"]]
    expected_pairs = [(w, i) for w in (284, 285, 286) for i in (284, 285, 286)]
    assert pairs == expected_pairs

    # Verify per-world shared hashes and independent label/metric reconstruction
    for w in (284, 285, 286):
        w_info = payload["worlds"][str(w)]
        assert w_info["router_n_params"] == 256
        assert w_info["router_fp_trained"] == w_info["router_fp_after"] != w_info["router_fp_init"]

        train = tr.generate_train(w)
        clauses = train["clauses"]
        starts = train["starts"]
        goals = av.sample_train_goals(clauses, w)
        labels = _indep_labels(clauses, starts, goals)

        assert av.digest(clauses) == w_info["train_clauses_sha256"]
        assert av.digest(starts) == w_info["train_starts_sha256"]
        assert av.digest(goals) == w_info["train_goals_sha256"]
        assert av.digest(labels.astype(np.float32)) == w_info["train_labels_sha256"]

        assert av.digest(av.make_head_bank(w)) == w_info["bank_sha256"]
        batches = np.random.default_rng(w * 1000 + 39).integers(0, 4096, size=(1500, 64))
        assert av.digest(batches)[:16] == w_info["batch_sha256"]
        w_runs = [r for r in payload["runs"] if r["world_seed"] == w]
        assert len(w_runs) == 3
        for r in w_runs:
            # Glorot rounding differs across GPU and CPU. Compare probes across devices.
            probes = hi.probe_g(av.init_head_params(r["init_seed"]))
            for key, value in probes.items():
                assert r["g_before"][key] == pytest.approx(value, abs=1e-6)
            assert r["head_fp_init"] == payload["runs"][r["init_seed"] - 284]["head_fp_init"]
            assert r["head_n_params"] == 65
            assert r["head_fp_trained"] == r["head_fp_after"] != r["head_fp_init"]
            assert r["bank_sha256"] == w_info["bank_sha256"]
            assert r["batch_sha256"] == w_info["batch_sha256"]
            assert r["train_clauses_sha256"] == w_info["train_clauses_sha256"]
            assert r["train_goals_sha256"] == w_info["train_goals_sha256"]
            assert r["train_labels_sha256"] == w_info["train_labels_sha256"]

            q_all = hi.decode_f32_b64(r["q_f32_b64"], tuple(r["q_shape"]))
            assert q_all.shape == (4096, 3, 2)
            assert np.isfinite(q_all).all()
            assert av.digest(q_all) == r["q_sha256"]
            # Check the reported extreme outcomes without using the scorer.
            assert np.all((0 <= q_all) & (q_all <= 1))
            if r["init_seed"] == 286:
                np.testing.assert_array_equal(q_all >= .5, labels)
            else:
                assert np.all(q_all < .5)
            recomputed = hi.score_all_horizons(q_all, labels)
            assert r["metrics"] == recomputed
            assert r["classification"] == hi.classify_run(recomputed)

    expected_gates = hi.evaluate_gates(payload["runs"])
    assert payload["gates"] == expected_gates
    assert payload["passed"] == expected_gates["passed"]

    # Mutation rejection
    bad = json.loads(json.dumps(payload["runs"][0]))
    q_mut = hi.decode_f32_b64(bad["q_f32_b64"], tuple(bad["q_shape"]))
    q_mut[0, 0, 0] = 1.0 - q_mut[0, 0, 0]
    assert av.digest(q_mut) != bad["q_sha256"]
