"""Unit tests for J281-route-eval (DEV seed 1402 n=4 and mocks only)."""

from __future__ import annotations

import gzip
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Tuple

import jax.numpy as jnp
import numpy as np
import pytest

from experiments import branch_env as j257
from experiments import preview_worlds as j279
from experiments import route_eval as j281


def _mock_tagged(world: j257.BranchWorld) -> j257.BranchWorld:
    """Mock J280 tagger: prepend root -1 with vector e1, edge 0 to old root 0."""
    e1 = np.zeros(j257.VEC_DIM, dtype=np.float32)
    e1[1] = np.float32(1.0)
    node_vecs = dict(world.node_vecs)
    node_vecs[-1] = e1
    edges = dict(world.edges)
    edges[(-1, 0)] = world.root_id
    return replace(world, root_id=-1, node_vecs=node_vecs, edges=edges)


class _MockTaggedPolicy:
    """Mock J280 TaggedPolicy wrapping J279 PreviewDemoPolicy over the extra root."""

    def __init__(self, fixed_side: int | None = None) -> None:
        self._inner = j279.PreviewDemoPolicy(fixed_side=fixed_side)

    def init_state(self) -> Dict[str, Any]:
        return {"phase": "tag", "inner": self._inner.init_state()}

    def step(self, obs: j257.Observation, state: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        if state["phase"] == "tag":
            return j257.INSPECT_0, {"phase": "first", "inner": state["inner"]}
        inner_obs = obs
        if state["phase"] == "first":
            one_hot = np.zeros_like(obs.last_outcome)
            one_hot[j257.OUTCOME_INITIAL] = np.float32(1.0)
            inner_obs = replace(obs, last_outcome=one_hot)
        action, new_inner = self._inner.step(inner_obs, state["inner"])
        return action, {"phase": "run", "inner": new_inner}


class _NeverReachForkPolicy:
    """Always abstains immediately so the fork is never reached."""

    def init_state(self) -> Dict[str, Any]:
        return {}

    def step(self, obs: j257.Observation, state: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        return j257.ABSTAIN, state


def test_no_joint_route_import_at_module_load() -> None:
    import subprocess
    subprocess.run([sys.executable, "-c",
                    "import sys, experiments.route_eval\n"
                    "assert \"experiments.joint_route\" not in sys.modules"], check=True)


def test_first_divergence_diagnostic() -> None:
    opt = j281.optimal_tagged_actions(delay=1, winning_side=1)
    assert opt == (j257.INSPECT_0,) * 4 + (j257.INSPECT_1, j257.ANSWER)
    assert j281.first_divergence(opt, opt) is None
    wrong_fork = opt[:4] + (j257.INSPECT_0, j257.ANSWER)
    assert j281.first_divergence(wrong_fork, opt) == 4
    short = opt[:2]
    assert j281.first_divergence(short, opt) == 2


def test_grouping_presentation_and_fixed_controls_dev1402() -> None:
    quartets = j279.preview_worlds(seed=j279.DEV_SEED, n=4, delay=1)
    res_script = j281.evaluate_preview_quartets(
        policy_id="script",
        quartets=quartets,
        tagged_fn=_mock_tagged,
        script_policy=_MockTaggedPolicy(fixed_side=None),
    )
    assert res_script["all_four_rate"] == 1.0
    assert res_script["order_pair_rate"] == 1.0
    assert res_script["episode_accuracy"] == 1.0
    assert res_script["fork_reached_rate"] == 1.0
    assert res_script["fork_accuracy"] == 1.0
    assert res_script["fork_missing_count"] == 0
    assert res_script["first_divergence_count"] == 0

    for side in (0, 1):
        res_fixed = j281.evaluate_preview_quartets(
            policy_id=f"fixed_{side}",
            quartets=quartets,
            tagged_fn=_mock_tagged,
            script_policy=_MockTaggedPolicy(fixed_side=side),
        )
        assert res_fixed["episode_accuracy"] == 0.5
        assert res_fixed["order_pair_rate"] == 0.0
        assert res_fixed["all_four_rate"] == 0.0
        if side == 0:
            assert res_fixed["fork_choice_0_count"] == 16
            assert res_fixed["fork_choice_1_count"] == 0
        else:
            assert res_fixed["fork_choice_0_count"] == 0
            assert res_fixed["fork_choice_1_count"] == 16


def test_missing_fork_counts_against_accuracy() -> None:
    quartets = j279.preview_worlds(seed=j279.DEV_SEED, n=2, delay=1)
    res = j281.evaluate_preview_quartets(
        policy_id="never_reach",
        quartets=quartets,
        tagged_fn=_mock_tagged,
        script_policy=_NeverReachForkPolicy(),
    )
    assert res["fork_reached_rate"] == 0.0
    assert res["fork_accuracy"] == 0.0
    assert res["fork_missing_count"] == 8
    assert res["episode_accuracy"] == 0.0
    assert res["all_four_rate"] == 0.0


def test_gate_edges() -> None:
    def _delay_block(
        script_all4: float = 1.0,
        f0_ep: float = 0.5,
        f0_pair: float = 0.0,
        f0_all4: float = 0.0,
        f1_ep: float = 0.5,
        f1_pair: float = 0.0,
        f1_all4: float = 0.0,
        al_all4: float = 0.95,
        rs_all4: float = 0.0,
        rs_pair: float = 0.0,
    ) -> Dict[str, Any]:
        return {
            "d1": {
                "script": {"all_four_rate": script_all4},
                "fixed_0": {"episode_accuracy": f0_ep, "order_pair_rate": f0_pair, "all_four_rate": f0_all4},
                "fixed_1": {"episode_accuracy": f1_ep, "order_pair_rate": f1_pair, "all_four_rate": f1_all4},
                "aligned": {"all_four_rate": al_all4},
                "aligned_reset": {"all_four_rate": rs_all4, "order_pair_rate": rs_pair},
            }
        }

    # PASS
    g_pass = j281.evaluate_seed_gates(
        by_delay=_delay_block(),
        legacy_script={"all_eight_rate": 1.0},
        legacy_aligned={"all_eight_rate": 0.95},
    )
    assert g_pass["status"] == "PASS"

    # FAIL: low legacy
    g_fail_leg = j281.evaluate_seed_gates(
        by_delay=_delay_block(),
        legacy_script={"all_eight_rate": 1.0},
        legacy_aligned={"all_eight_rate": 0.85},
    )
    assert g_fail_leg["status"] == "FAIL"

    # FAIL: drop vs reset < 20pp
    g_fail_drop = j281.evaluate_seed_gates(
        by_delay=_delay_block(al_all4=0.90, rs_all4=0.75),
        legacy_script={"all_eight_rate": 1.0},
        legacy_aligned={"all_eight_rate": 0.95},
    )
    assert g_fail_drop["status"] == "FAIL"

    # INCONCLUSIVE: script < 1.0
    g_inc_script = j281.evaluate_seed_gates(
        by_delay=_delay_block(script_all4=0.9),
        legacy_script={"all_eight_rate": 1.0},
        legacy_aligned={"all_eight_rate": 0.95},
    )
    assert g_inc_script["status"] == "INCONCLUSIVE"

    # INCONCLUSIVE: fixed_0 pair > 0
    g_inc_fixed = j281.evaluate_seed_gates(
        by_delay=_delay_block(f0_pair=0.25),
        legacy_script={"all_eight_rate": 1.0},
        legacy_aligned={"all_eight_rate": 0.95},
    )
    assert g_inc_fixed["status"] == "INCONCLUSIVE"

    # INCONCLUSIVE: reset pair > 0
    g_inc_reset = j281.evaluate_seed_gates(
        by_delay=_delay_block(rs_pair=0.25),
        legacy_script={"all_eight_rate": 1.0},
        legacy_aligned={"all_eight_rate": 0.95},
    )
    assert g_inc_reset["status"] == "INCONCLUSIVE"

    # INCONCLUSIVE: legacy script < 1.0
    g_inc_leg = j281.evaluate_seed_gates(
        by_delay=_delay_block(),
        legacy_script={"all_eight_rate": 0.9},
        legacy_aligned={"all_eight_rate": 0.95},
    )
    assert g_inc_leg["status"] == "INCONCLUSIVE"


def test_reset_at_fork_invokes_h0_before_fork_step(monkeypatch: pytest.MonkeyPatch) -> None:
    observed_states = []

    def _fake_step(params: Any, obs_vec: Any, state: Any) -> Any:
        observed_states.append(float(state[0]))

        class _Out:
            logits = jnp.array([0.0, 10.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
            margin = 10.0
            state = jnp.array([99.0], dtype=jnp.float32)

        return _Out()

    monkeypatch.setattr(j281, "_step", _fake_step)
    monkeypatch.setattr(j281.j276, "_step", _fake_step)
    legacy = j281.j276.build_interior_stop_groups(seed=1402, n=2)
    monkeypatch.setattr(j281.j276, "build_interior_stop_groups", lambda **kwargs: legacy)
    quartets = j279.preview_worlds(seed=j279.DEV_SEED, n=1, delay=1)
    world = _mock_tagged(quartets[0].worlds[("AB", "A")])
    params = {"h0": jnp.array([0.0], dtype=jnp.float32)}

    rec = j281.run_preview_neural_episode(
        world,
        params,
        group_id=quartets[0].group_id,
        delay=1,
        order="AB",
        goal_label="A",
        policy_id="aligned_reset",
        presentation_order=("AB_A",),
        reset_at_fork=True,
    )
    assert rec.fork_reached is True
    # Steps before fork: root -1 (h0=0), 0 (99), 1 (99), 2 (99), then fork node 3 (reset -> 0).
    assert observed_states[0] == 0.0
    assert observed_states[1] == 99.0
    assert observed_states[2] == 99.0
    assert observed_states[3] == 99.0
    assert observed_states[4] == 0.0


def test_score_with_injected_mocks_writes_report_and_traces(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_step(params: Any, obs_vec: Any, st: Any) -> Any:
        class _Out:
            logits = jnp.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
            margin = 10.0
            state = st

        return _Out()

    monkeypatch.setattr(j281, "_step", _fake_step)
    monkeypatch.setattr(j281.j276, "_step", _fake_step)
    legacy = j281.j276.build_interior_stop_groups(seed=1402, n=2)
    monkeypatch.setattr(j281.j276, "build_interior_stop_groups", lambda **kwargs: legacy)
    call_order = []

    def _fake_load(data_dir: Path) -> Dict[str, Any]:
        call_order.append("load_frozen")
        dummy = {"h0": jnp.zeros((1,), dtype=jnp.float32)}
        return {"authored": dummy, "aligned_s1102": dummy}

    out_dir = tmp_path / "eval_out"
    report = j281.score(
        data_dir=tmp_path,
        output_dir=out_dir,
        fit_seeds=(1102,),
        delays=(1,),
        n_quartets=2,
        n_legacy_groups=2,
        load_frozen_fn=_fake_load,
        tagged_fn=_mock_tagged,
        tagged_policy_cls=_MockTaggedPolicy,
    )
    assert call_order == ["load_frozen"]
    assert "s1102" in report["blocks"]
    report_path = out_dir / "report.json"
    assert report_path.exists()
    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    assert loaded["schema"] == "j281_route_eval_v1"

    trace_file = out_dir / "traces" / "s1102_d1_script.jsonl.gz"
    assert trace_file.exists()
    with gzip.open(trace_file, "rt", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    assert len(rows) == 8
    assert {"world_id", "group_id", "delay", "correct_side", "policy_id", "actions", "outcomes", "ops_used", "correct", "fork_reached", "fork_choice", "obs_seq_hash", "terminated_by"}.issubset(rows[0].keys())


def test_tagged_policy_integration():
    from experiments import joint_route, preview_worlds, route_eval

    for delay in (1, 2, 3):
        groups = preview_worlds.preview_worlds(seed=1402, n=4, delay=delay)
        for side in (None, 0, 1):
            result = route_eval.evaluate_preview_quartets(
                policy_id="dev", quartets=groups, tagged_fn=joint_route.tagged,
                script_policy=joint_route.TaggedPolicy(fixed_side=side),
            )
            assert result["episode_accuracy"] == (1.0 if side is None else 0.5)
            assert result["order_pair_rate"] == (1.0 if side is None else 0.0)
