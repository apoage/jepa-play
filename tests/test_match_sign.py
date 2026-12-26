"""Independent verification and replay tests for J251 match-sign."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import action_values as av
from experiments import goal_rollout as gr
from experiments import head_init as hi
from experiments import match_sign as ms
from experiments import two_relations as tr


def _indep_labels(clauses: np.ndarray, starts: np.ndarray, goals: np.ndarray) -> np.ndarray:
    n = len(starts)
    out = np.zeros((n, len(ms.HORIZONS), 2), dtype=bool)
    for i in range(n):
        succ = gr.parse_graph_tokens(clauses[i])
        s = int(starts[i])
        g = int(goals[i])
        for h_idx, h in enumerate(ms.HORIZONS):
            for code in range(1 << h):
                cur = s
                first = (code >> (h - 1)) & 1
                for k in range(h):
                    bit = (code >> (h - 1 - k)) & 1
                    cur = succ[bit][cur]
                if cur == g:
                    out[i, h_idx, first] = True
    return out


def _indep_flip_init(seed: int, flip: bool) -> dict:
    params = av.init_head_params(seed)
    if flip:
        params = dict(params, w1=params["w1"].at[0, :].set(-params["w1"][0, :]))
    return params


def test_polarity_boundary_cases():
    assert ms.classify_polarity({"g(1,1)": 0.6, "g(0,1)": 0.5}) == "positive"
    assert ms.classify_polarity({"g(1,1)": 0.5, "g(0,1)": 0.6}) == "negative"
    assert ms.classify_polarity({"g(1,1)": 0.5, "g(0,1)": 0.5}) == "tie"


def test_gates_logic_and_boundaries():
    def _mk_runs(pos_cls, neg_cls, invalid_seed=None):
        runs = []
        for idx, s in enumerate(ms.SEEDS):
            if invalid_seed == s:
                runs.append(dict(world_seed=s, flip_similarity=False, polarity="positive", classification=pos_cls[idx]))
                runs.append(dict(world_seed=s, flip_similarity=True, polarity="positive", classification=pos_cls[idx]))
            else:
                runs.append(dict(world_seed=s, flip_similarity=False, polarity="positive", classification=pos_cls[idx]))
                runs.append(dict(world_seed=s, flip_similarity=True, polarity="negative", classification=neg_cls[idx]))
        return runs

    # All 4 positive learned, 4/4 negative collapsed -> PASS
    g = ms.evaluate_gates(_mk_runs(["learned"] * 4, ["collapsed"] * 4))
    assert g["status"] == "PASS" and g["passed"] is True

    # All 4 positive learned, 3/4 negative collapsed -> PASS (boundary)
    g = ms.evaluate_gates(_mk_runs(["learned"] * 4, ["collapsed", "collapsed", "collapsed", "mixed"]))
    assert g["status"] == "PASS" and g["passed"] is True

    # All 4 positive learned, 2/4 negative collapsed -> FAIL (boundary)
    g = ms.evaluate_gates(_mk_runs(["learned"] * 4, ["collapsed", "collapsed", "mixed", "mixed"]))
    assert g["status"] == "FAIL" and g["passed"] is False

    # 3/4 positive learned, 4/4 negative collapsed -> FAIL
    g = ms.evaluate_gates(_mk_runs(["learned", "learned", "learned", "mixed"], ["collapsed"] * 4))
    assert g["status"] == "FAIL" and g["passed"] is False

    # Pair missing negative arm -> INCONCLUSIVE
    g = ms.evaluate_gates(_mk_runs(["learned"] * 4, ["collapsed"] * 4, invalid_seed=287))
    assert g["status"] == "INCONCLUSIVE" and g["passed"] is False


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_scored_report_replay(suffix):
    path = Path(f"notes/results/match-sign{suffix}.json")
    assert path.exists(), "Run experiments.match_sign first"
    payload = json.loads(path.read_text())
    assert payload["config"] == ms.CONFIG
    assert payload["config_sha256"] == hashlib.sha256(
        json.dumps(ms.CONFIG, sort_keys=True).encode()
    ).hexdigest()

    keys = [(r["world_seed"], r["flip_similarity"]) for r in payload["runs"]]
    expected_keys = [(s, f) for s in ms.SEEDS for f in (False, True)]
    assert keys == expected_keys

    for s in ms.SEEDS:
        w_info = payload["worlds"][str(s)]
        assert w_info["router_n_params"] == 256
        assert w_info["router_fp_trained"] == w_info["router_fp_after"] != w_info["router_fp_init"]

        train = tr.generate_train(s)
        clauses = train["clauses"]
        starts = train["starts"]
        goals = av.sample_train_goals(clauses, s)
        labels = _indep_labels(clauses, starts, goals)

        assert av.digest(clauses) == w_info["train_clauses_sha256"]
        assert av.digest(starts) == w_info["train_starts_sha256"]
        assert av.digest(goals) == w_info["train_goals_sha256"]
        assert av.digest(labels.astype(np.float32)) == w_info["train_labels_sha256"]
        assert av.digest(av.make_head_bank(s)) == w_info["bank_sha256"]

        batches = np.random.default_rng(s * 1000 + 39).integers(0, 4096, size=(1500, 64))
        assert av.digest(batches)[:16] == w_info["batch_sha256"]

        pair = [r for r in payload["runs"] if r["world_seed"] == s]
        assert len(pair) == 2
        orig, flip = pair[0], pair[1]
        assert orig["head_fp_init"] != flip["head_fp_init"]
        assert orig["batch_sha256"] == flip["batch_sha256"] == w_info["batch_sha256"]

        for r in pair:
            # Verify initial probes match independently constructed (possibly flipped) init
            probes = hi.probe_g(_indep_flip_init(s, r["flip_similarity"]))
            for key, value in probes.items():
                assert r["g_before"][key] == pytest.approx(value, abs=1e-6)
            assert r["polarity"] == ms.classify_polarity(r["g_before"])
            assert r["head_n_params"] == 65
            assert r["head_fp_trained"] == r["head_fp_after"] != r["head_fp_init"]
            assert r["bank_sha256"] == w_info["bank_sha256"]
            assert r["train_clauses_sha256"] == w_info["train_clauses_sha256"]
            assert r["train_goals_sha256"] == w_info["train_goals_sha256"]
            assert r["train_labels_sha256"] == w_info["train_labels_sha256"]

            q_all = hi.decode_f32_b64(r["q_f32_b64"], tuple(r["q_shape"]))
            assert q_all.shape == (4096, 3, 2)
            assert np.isfinite(q_all).all()
            assert np.all((0 <= q_all) & (q_all <= 1))
            assert av.digest(q_all) == r["q_sha256"]

            recomputed = hi.score_all_horizons(q_all, labels)
            assert r["metrics"] == recomputed
            assert r["classification"] == hi.classify_run(recomputed)

    expected_gates = ms.evaluate_gates(payload["runs"])
    assert payload["gates"] == expected_gates
    assert payload["passed"] == expected_gates["passed"]

    # Mutation rejection
    bad = json.loads(json.dumps(payload["runs"][0]))
    q_mut = hi.decode_f32_b64(bad["q_f32_b64"], tuple(bad["q_shape"]))
    q_mut[0, 0, 0] = 1.0 - q_mut[0, 0, 0]
    assert av.digest(q_mut) != bad["q_sha256"]
