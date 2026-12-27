"""Synthetic CPU-only unit tests for experiments.compact_live (J675)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import jax.numpy as jnp
import pytest

from experiments import compact_live as cl


def _make_row(
    policy: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    *,
    actions: List[int] | None = None,
    success: bool = True,
    terminated_by: str = "ANSWER",
    invalid: int = 0,
    reads: int = 0,
    scans: int = 0,
    unsupported_answer: bool = False,
) -> Dict[str, Any]:
    if actions is None:
        actions = [5] if terminated_by == "ABSTAIN" else [4]
    return {
        "policy": policy,
        "variant": cl.MEMORY_VARIANT,
        "seed": seed,
        "delay": delay,
        "order": order,
        "goal": goal,
        "mode": mode,
        "actions": list(actions),
        "outcomes": [0] * len(actions),
        "invalid": invalid,
        "reads": reads,
        "scans": scans,
        "at_goal": success,
        "success": success,
        "unsupported_answer": unsupported_answer,
        "terminated_by": terminated_by,
    }


def _fake_replay(delay, order, goal, mode, actions):
    term = actions[-1]
    if term == 5:
        return {
            "outcomes": [0] * len(actions),
            "invalid": 0,
            "reads": 0,
            "scans": 0,
            "at_goal": False,
            "success": False,
            "unsupported_answer": False,
        }
    return {
        "outcomes": [0] * len(actions),
        "invalid": 0,
        "reads": 0,
        "scans": 0,
        "at_goal": True,
        "success": True,
        "unsupported_answer": False,
    }


def _write_dataset(
    root: Path,
    *,
    policies=("rotated_2901",),
    seeds=(675000, 675001),
    delays=(1,),
    orders=(0, 1),
    goals=(0, 1),
    modes=("clean", "offline_complete"),
    erased_success: bool = False,
    plain_success: bool = False,
    never_action: int = 5,
    never_term: str = "ABSTAIN",
    early_unsupported: bool = False,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for key in cl.FILE_NAMES:
        rows = []
        for p in policies:
            for s in seeds:
                for d in delays:
                    for o in orders:
                        for g in goals:
                            for m in modes:
                                if key.endswith("_never"):
                                    rows.append(
                                        _make_row(
                                            p, s, d, o, g, m,
                                            actions=[never_action],
                                            success=never_action != 5,
                                            terminated_by=never_term,
                                        )
                                    )
                                elif key == "augmented_erased":
                                    rows.append(
                                        _make_row(
                                            p, s, d, o, g, m,
                                            actions=[4] if erased_success else [5],
                                            success=erased_success,
                                            terminated_by="ANSWER" if erased_success else "ABSTAIN",
                                        )
                                    )
                                elif key == "plain_late":
                                    rows.append(
                                        _make_row(
                                            p, s, d, o, g, m,
                                            actions=[4] if plain_success else [5],
                                            success=plain_success,
                                            terminated_by="ANSWER" if plain_success else "ABSTAIN",
                                        )
                                    )
                                elif key == "augmented_early" and early_unsupported:
                                    rows.append(
                                        _make_row(
                                            p, s, d, o, g, m,
                                            actions=[4],
                                            success=True,
                                            unsupported_answer=True,
                                        )
                                    )
                                else:
                                    rows.append(_make_row(p, s, d, o, g, m))
        path = root / cl.FILE_NAMES[key]
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_swap_predictor_bundle_recomputes_h0(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_cell = SimpleNamespace(
        initial_state=lambda base, params: jnp.zeros((cl.COMPACT_STATE_SIZE,), dtype=jnp.float32)
    )
    monkeypatch.setattr(cl, "_get_visibility_cell", lambda: fake_cell)

    trained = {
        "h0": jnp.ones((cl.FULL_STATE_SIZE,), dtype=jnp.float32),
        "base": {"w1": jnp.zeros((2, 2), dtype=jnp.float32)},
        "params": {"old": jnp.zeros((1,), dtype=jnp.float32)},
        "target": {"old": jnp.zeros((1,), dtype=jnp.float32)},
        "read_map": jnp.zeros((7, 66), dtype=jnp.float32),
    }
    swapped = cl.swap_predictor_bundle(
        trained,
        {"new": jnp.ones((2,), dtype=jnp.float32)},
        {"new": jnp.ones((2,), dtype=jnp.float32)},
        name="rotated_2901",
    )
    assert swapped["h0"].shape == (cl.COMPACT_STATE_SIZE,)
    assert "new" in swapped["params"] and "old" not in swapped["params"]
    assert swapped["read_map"] is trained["read_map"]
    assert swapped["base"] is trained["base"]


def test_score_pass_and_superiority(tmp_path: Path) -> None:
    _write_dataset(tmp_path, erased_success=False, plain_success=False)
    res = cl.score(
        tmp_path,
        expected_policies=("rotated_2901",),
        seeds=(675000, 675001),
        delays=(1,),
        orders=(0, 1),
        goals=(0, 1),
        modes=("clean", "offline_complete"),
        min_strict_groups=2,
        max_group_loss_vs_j598=1,
        min_group_gain_over_erased=2,
        min_gain_over_plain=2,
        replay_fn=_fake_replay,
    )
    assert res["overall_pass"] is True
    assert res["superior_to_plain"] is True
    sg = res["strict_groups"]["rotated_2901"]
    assert sg["augmented_late"] == 2
    assert sg["j598_late"] == 2
    assert sg["augmented_erased"] == 0
    assert sg["plain_late"] == 0


def test_score_fails_when_never_not_action_5(tmp_path: Path) -> None:
    _write_dataset(tmp_path, never_action=4, never_term="ANSWER")
    res = cl.score(
        tmp_path,
        expected_policies=("rotated_2901",),
        seeds=(675000, 675001),
        delays=(1,),
        orders=(0, 1),
        goals=(0, 1),
        modes=("clean", "offline_complete"),
        min_strict_groups=2,
        min_group_gain_over_erased=2,
        replay_fn=_fake_replay,
    )
    assert res["overall_pass"] is False
    assert res["never"]["augmented"]["policies"]["rotated_2901"]["all_safe"] is False


def test_run_eval_uses_mocks_and_writes_all_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "out"
    calls: List[tuple[str, int, str]] = []

    fake_jgm = SimpleNamespace(
        load_policy=lambda base, pred, fit, fam, name: {
            "h0": jnp.zeros((cl.FULL_STATE_SIZE,), dtype=jnp.float32),
            "base": {},
            "params": {},
            "target": {},
            "read_map": jnp.zeros((7, 66), dtype=jnp.float32),
        },
        make_step=lambda fam, arm: (lambda p, h, x: arm),
    )
    fake_te = SimpleNamespace(
        load_trained_bundle=lambda tdir, name, orig: orig,
    )
    fake_pe = SimpleNamespace(
        load_checkpoint=lambda path: (
            {"p": jnp.zeros((1,), dtype=jnp.float32)},
            {"t": jnp.zeros((1,), dtype=jnp.float32)},
        )
    )
    fake_cell = SimpleNamespace(
        initial_state=lambda base, params: jnp.zeros((cl.COMPACT_STATE_SIZE,), dtype=jnp.float32)
    )
    fake_ll = SimpleNamespace(
        make_episode_encoder=lambda goal_variant, delay: goal_variant
    )

    def _run_ep(**kw):
        calls.append((kw["policy_name"], kw["seed"], kw["encode_fn"]))
        is_never = kw["encode_fn"] == "never"
        return _make_row(
            kw["policy_name"],
            kw["seed"],
            kw["delay"],
            kw["order"],
            kw["goal"],
            kw["mode"],
            actions=[5] if is_never else [4],
            success=not is_never,
            terminated_by="ABSTAIN" if is_never else "ANSWER",
        )

    fake_fe = SimpleNamespace(run_memory_episode=_run_ep)
    fake_ps = SimpleNamespace(
        MEMORY_MODES=("clean",),
        score_memory_rows=lambda rows, **kw: {
            "policies": {
                p: {
                    "overall": {
                        "count": len(rows),
                        "success": len(rows),
                        "success_rate": 1.0,
                        "unsupported": 0,
                        "invalid": 0,
                        "reads": 0,
                        "scans": 0,
                        "timeouts": 0,
                    },
                    "by_mode": {
                        "clean": {"success_rate": 1.0}
                    },
                    "complete_reads": 0,
                }
                for p in kw["expected_policies"]
            },
            "episodes": {
                (r["policy"], r["seed"], r["delay"], r["order"], r["goal"], r["mode"]): r["success"]
                for r in rows
            },
        },
    )

    monkeypatch.setattr(cl, "_get_joint_goal_memory", lambda: fake_jgm)
    monkeypatch.setattr(cl, "_get_timing_eval", lambda: fake_te)
    monkeypatch.setattr(cl, "_get_predictive_eval", lambda: fake_pe)
    monkeypatch.setattr(cl, "_get_visibility_cell", lambda: fake_cell)
    monkeypatch.setattr(cl, "_get_late_live", lambda: fake_ll)
    monkeypatch.setattr(cl, "_get_feedback_eval", lambda: fake_fe)
    monkeypatch.setattr(cl, "_get_persistence_score", lambda: fake_ps)

    result = cl.run_eval(
        "base", "pred", "fit", "trained", "compact",
        out_dir=out_dir,
        expected_names=("rotated_2901",),
        seeds=(675000,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
    )
    assert len(calls) == len(cl.SCHEDULE)
    for key, fname in cl.FILE_NAMES.items():
        assert (out_dir / fname).is_file()
        assert result["counts"][key] == 1
    assert (out_dir / cl.SCORES_FILE).is_file()
