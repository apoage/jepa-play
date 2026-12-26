"""Independent verification and replay tests for J252 aligned-inputs."""

import hashlib
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import action_values as av
from experiments import aligned_inputs as ai
from experiments import goal_rollout as gr
from experiments import head_init as hi
from experiments import two_relations as tr


def _indep_labels(clauses: np.ndarray, starts: np.ndarray, goals: np.ndarray) -> np.ndarray:
    n = len(starts)
    out = np.zeros((n, len(ai.HORIZONS), 2), dtype=bool)
    for i in range(n):
        succ = gr.parse_graph_tokens(clauses[i])
        s = int(starts[i])
        g = int(goals[i])
        for h_idx, h in enumerate(ai.HORIZONS):
            for code in range(1 << h):
                cur = s
                first = (code >> (h - 1)) & 1
                for k in range(h):
                    bit = (code >> (h - 1 - k)) & 1
                    cur = succ[bit][cur]
                if cur == g:
                    out[i, h_idx, first] = True
    return out


def _indep_aligned_init(seed: int, align: bool) -> dict:
    params = av.init_head_params(seed)
    if align:
        signs = jnp.where(params["w2"][:, 0] >= 0.0, jnp.float32(1.0), jnp.float32(-1.0))
        w1 = (jnp.abs(params["w1"]) * signs[None, :]).astype(jnp.float32)
        params = dict(params, w1=w1)
    return params


def test_aligned_init_preserves_magnitudes_and_other_params():
    for s in ai.SEEDS:
        orig = av.init_head_params(s)
        aligned = _indep_aligned_init(s, True)
        assert aligned["w1"].dtype == jnp.float32
        assert np.allclose(np.abs(np.asarray(aligned["w1"])), np.abs(np.asarray(orig["w1"])))
        assert np.array_equal(np.asarray(aligned["b1"]), np.asarray(orig["b1"]))
        assert np.array_equal(np.asarray(aligned["w2"]), np.asarray(orig["w2"]))
        assert np.array_equal(np.asarray(aligned["b2"]), np.asarray(orig["b2"]))
        # Every hidden unit has positive product of w1[r, h] * w2[h, 0] for both rows r in {0, 1}
        prod = np.asarray(aligned["w1"]) * np.asarray(aligned["w2"])[:, 0][None, :]
        assert np.all(prod >= 0.0)


def test_train_head_rejects_simultaneous_flip_and_align():
    with pytest.raises(ValueError, match="flip_similarity"):
        av.train_head(291, {}, flip_similarity=True, align_inputs=True)


def test_monotone_boundary_cases():
    mono = {"g(0,0)": 0.1, "g(0,1)": 0.4, "g(1,0)": 0.3, "g(1,1)": 0.8}
    assert ai.is_strictly_monotone_both(mono) is True

    # Equal on any of the four corner edges must fail strict monotonicity
    assert ai.is_strictly_monotone_both({**mono, "g(1,0)": 0.1}) is False
    assert ai.is_strictly_monotone_both({**mono, "g(1,1)": 0.4}) is False
    assert ai.is_strictly_monotone_both({**mono, "g(0,1)": 0.1}) is False
    assert ai.is_strictly_monotone_both({**mono, "g(1,1)": 0.3}) is False


def test_gates_logic_and_boundaries():
    mono = {"g(0,0)": 0.1, "g(0,1)": 0.4, "g(1,0)": 0.3, "g(1,1)": 0.8}
    non_mono = {"g(0,0)": 0.5, "g(0,1)": 0.4, "g(1,0)": 0.3, "g(1,1)": 0.8}

    def _mk_runs(orig_cls, aligned_cls, aligned_g=mono):
        runs = []
        for idx, s in enumerate(ai.SEEDS):
            runs.append(dict(world_seed=s, align_inputs=False, g_before=non_mono, classification=orig_cls[idx]))
            runs.append(dict(world_seed=s, align_inputs=True, g_before=aligned_g, classification=aligned_cls[idx]))
        return runs

    # All 4 aligned learned -> PASS
    g = ai.evaluate_gates(_mk_runs(["collapsed"] * 4, ["learned"] * 4), frozen_controls_ok=True)
    assert g["status"] == "PASS" and g["passed"] is True
    assert g["wins"] == 4 and g["losses"] == 0 and g["descriptive_improvement"] is True

    # 3/4 aligned learned, 2 wins 0 losses -> FAIL robustness, True descriptive
    g = ai.evaluate_gates(
        _mk_runs(["learned", "collapsed", "collapsed", "collapsed"], ["learned", "learned", "learned", "collapsed"]),
        frozen_controls_ok=True,
    )
    assert g["status"] == "FAIL" and g["passed"] is False
    assert g["wins"] == 2 and g["losses"] == 0 and g["descriptive_improvement"] is True

    # 1 win 0 losses -> FAIL robustness, False descriptive (boundary)
    g = ai.evaluate_gates(
        _mk_runs(["learned", "learned", "collapsed", "collapsed"], ["learned", "learned", "learned", "collapsed"]),
        frozen_controls_ok=True,
    )
    assert g["status"] == "FAIL"
    assert g["wins"] == 1 and g["losses"] == 0 and g["descriptive_improvement"] is False

    # 2 wins 1 loss -> FAIL robustness, False descriptive (boundary)
    g = ai.evaluate_gates(
        _mk_runs(["learned", "collapsed", "collapsed", "collapsed"], ["collapsed", "learned", "learned", "collapsed"]),
        frozen_controls_ok=True,
    )
    assert g["status"] == "FAIL"
    assert g["wins"] == 2 and g["losses"] == 1 and g["descriptive_improvement"] is False

    # Non-monotone aligned arm -> INCONCLUSIVE
    g = ai.evaluate_gates(_mk_runs(["collapsed"] * 4, ["learned"] * 4, aligned_g=non_mono), frozen_controls_ok=True)
    assert g["status"] == "INCONCLUSIVE" and g["passed"] is False

    # Invalid frozen controls -> INCONCLUSIVE
    g = ai.evaluate_gates(_mk_runs(["collapsed"] * 4, ["learned"] * 4), frozen_controls_ok=False)
    assert g["status"] == "INCONCLUSIVE" and g["passed"] is False


@pytest.mark.parametrize("suffix", ["", "-repeat"])
def test_scored_report_replay(suffix):
    path = Path(f"notes/results/aligned-inputs{suffix}.json")
    assert path.exists(), "Run experiments.aligned_inputs first"
    payload = json.loads(path.read_text())
    assert payload["config"] == ai.CONFIG
    assert payload["config_sha256"] == hashlib.sha256(
        json.dumps(ai.CONFIG, sort_keys=True).encode()
    ).hexdigest()

    keys = [(r["world_seed"], r["align_inputs"]) for r in payload["runs"]]
    expected_keys = [(s, a) for s in ai.SEEDS for a in (False, True)]
    assert keys == expected_keys

    for s in ai.SEEDS:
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
        orig, aligned = pair[0], pair[1]
        assert orig["head_fp_init"] != aligned["head_fp_init"]
        assert orig["batch_sha256"] == aligned["batch_sha256"] == w_info["batch_sha256"]

        for r in pair:
            probes = hi.probe_g(_indep_aligned_init(s, r["align_inputs"]))
            for key, value in probes.items():
                assert r["g_before"][key] == pytest.approx(value, abs=1e-6)
            assert r["monotone_before"] == ai.is_strictly_monotone_both(r["g_before"])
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

    frozen_ok = ai.check_frozen_controls(payload["worlds"], payload["runs"])
    assert frozen_ok is True
    expected_gates = ai.evaluate_gates(payload["runs"], frozen_controls_ok=frozen_ok)
    assert payload["gates"] == expected_gates
    assert payload["passed"] == expected_gates["passed"]

    # Mutation rejection
    bad = json.loads(json.dumps(payload["runs"][0]))
    q_mut = hi.decode_f32_b64(bad["q_f32_b64"], tuple(bad["q_shape"]))
    q_mut[0, 0, 0] = 1.0 - q_mut[0, 0, 0]
    assert av.digest(q_mut) != bad["q_sha256"]


def test_reject_one_inconsistent_control():
    payload = json.loads(Path("notes/results/aligned-inputs.json").read_text())
    worlds, runs = payload["worlds"], payload["runs"]
    assert ai.check_frozen_controls(worlds, runs)
    for record in (runs[0], runs[1], worlds[str(ai.SEEDS[0])]):
        for field in ("batch_sha256", "bank_sha256", "train_clauses_sha256",
                      "train_goals_sha256", "train_labels_sha256"):
            saved = record[field]
            record[field] = "mismatched"
            assert not ai.check_frozen_controls(worlds, runs), field
            record[field] = saved
