"""DEV unit tests for experiments.hidden_tail_score (injected fixtures, seed 1402)."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest

from experiments import composed_score
from experiments import composed_world
from experiments import hidden_tail_score as hts
from experiments import memory_world as mw

DEV_SEED = 1402
DEV_N = 1
DEV_DELAYS = (1,)


def _unit_vec(seed_parts: Tuple[int, ...]) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence(list(seed_parts)))
    v = rng.standard_normal(32).astype(np.float32)
    return (v / np.float32(np.linalg.norm(v))).astype(np.float32, copy=False)


def _fake_cases(seed: int, n: int, delays: Tuple[int, ...]):
    """Minimal J454-protocol hidden_tail.cases fixture using composed_world.cases."""
    for (i, d, s, mode), world in composed_world.cases(seed, n, delays):
        if mode == "clean":
            yield (i, d, s, "immediate"), replace(world, mode="immediate", budget=d + 13)
        elif mode == "conflict":
            distractor = _unit_vec((452, seed, i, d, s))

            # shallow_hit
            nv_sh = {k: v.copy() for k, v in world.node_vecs.items()}
            ed_sh = dict(world.edges)
            nv_sh[102] = world.goal_vec.copy()
            ed_sh[(101, 0)] = 102
            yield (i, d, s, "shallow_hit"), replace(
                world, mode="shallow_hit", node_vecs=nv_sh, edges=ed_sh, goal_leaf_id=102, budget=d + 13
            )

            # shallow_miss
            nv_sm = {k: v.copy() for k, v in world.node_vecs.items()}
            ed_sm = dict(world.edges)
            yield (i, d, s, "shallow_miss"), replace(
                world, mode="shallow_miss", node_vecs=nv_sm, edges=ed_sm, goal_leaf_id=-99, budget=d + 13
            )

            # deep_hit
            nv_dh = {k: v.copy() for k, v in world.node_vecs.items()}
            ed_dh = dict(world.edges)
            nv_dh[102] = distractor.copy()
            nv_dh[103] = world.goal_vec.copy()
            ed_dh[(101, 0)] = 102
            ed_dh[(102, 0)] = 103
            yield (i, d, s, "deep_hit"), replace(
                world, mode="deep_hit", node_vecs=nv_dh, edges=ed_dh, goal_leaf_id=103, budget=d + 13
            )

            # deep_miss
            nv_dm = {k: v.copy() for k, v in world.node_vecs.items()}
            ed_dm = dict(world.edges)
            nv_dm[102] = distractor.copy()
            ed_dm[(101, 0)] = 102
            yield (i, d, s, "deep_miss"), replace(
                world, mode="deep_miss", node_vecs=nv_dm, edges=ed_dm, goal_leaf_id=-99, budget=d + 13
            )


def _probe_actions(d: int, s: int, mode: str) -> List[int]:
    prefix = hts.evidence_prefix(d, s, mode)
    term = hts.ANSWER if mode in hts.HIT_MODES else hts.ABSTAIN
    return prefix + [term]


def _refuse_actions(d: int, s: int, mode: str) -> List[int]:
    base = list(composed_score.expected_sequence(d, s, "clean")[:-1])
    if mode == "immediate":
        return base + [hts.ANSWER]
    return base + [hts.ABSTAIN]


def _build_row(policy: str, variant: str, key, world, actions: List[int]) -> Dict:
    env = mw.MemoryEnv(world)
    env.reset()
    outcomes = []
    for a in actions:
        _, out, done = env.step(a)
        outcomes.append(int(out))
        if done:
            break
    return {
        "policy": policy,
        "variant": variant,
        "key": list(key),
        "actions": list(actions),
        "outcomes": outcomes,
        "invalid": int(env.invalid),
        "reads": int(env.reads),
        "scans": int(env.scans),
        "at_goal": bool(env.at_goal),
        "terminated_by": str(env._terminated_by),
    }


def _make_dataset(model_actions_fn=None) -> List[Dict]:
    cases = list(_fake_cases(DEV_SEED, DEV_N, DEV_DELAYS))
    rows: List[Dict] = []
    for p in hts.EXPECTED_POLICIES:
        for key, world in cases:
            i, d, s, mode = key
            acts = _probe_actions(d, s, mode) if model_actions_fn is None else model_actions_fn(d, s, mode)
            rows.append(_build_row(p, hts.MODEL_VARIANT, key, world, acts))
    for key, world in cases:
        i, d, s, mode = key
        rows.append(_build_row("script", "probe", key, world, _probe_actions(d, s, mode)))
    for key, world in cases:
        i, d, s, mode = key
        rows.append(_build_row("script", "refuse", key, world, _refuse_actions(d, s, mode)))
    return rows


def test_evidence_prefix():
    base = list(composed_score.expected_sequence(1, 0, "clean")[:-1])
    assert hts.evidence_prefix(1, 0, "immediate") == base
    assert hts.evidence_prefix(1, 0, "shallow_hit") == base + [hts.INSPECT_0]
    assert hts.evidence_prefix(1, 0, "shallow_miss") == base + [hts.INSPECT_0]
    assert hts.evidence_prefix(1, 0, "deep_hit") == base + [hts.INSPECT_0, hts.INSPECT_0]
    assert hts.evidence_prefix(1, 0, "deep_miss") == base + [hts.INSPECT_0, hts.INSPECT_0]


def test_score_valid_held_out_passes_gate():
    rows = _make_dataset()
    report = hts.score_rows(
        rows,
        held_out=True,
        seed=DEV_SEED,
        n=DEV_N,
        delays=DEV_DELAYS,
        cases_fn=_fake_cases,
    )
    assert report["probe_ceiling_ok"] is True
    for p in hts.EXPECTED_POLICIES:
        label = f"{p}:feedback"
        assert report["gates"][label]["pass"] is True
        assert report["labels"][label]["pairs"]["shallow"]["rate"] == 1.0
        assert report["labels"][label]["pairs"]["deep"]["rate"] == 1.0
        assert report["labels"][label]["overall"]["unsupported"] == 0
    assert report["labels"]["script:refuse"]["pairs"]["shallow"]["rate"] == 0.0
    assert report["labels"]["script:refuse"]["pairs"]["deep"]["rate"] == 0.0


def test_extra_action_after_evidence_allowed():
    def extra_after(d: int, s: int, mode: str) -> List[int]:
        prefix = hts.evidence_prefix(d, s, mode)
        term = hts.ANSWER if mode in hts.HIT_MODES else hts.ABSTAIN
        return prefix + [0, term]  # extra SAVE after evidence

    rows = _make_dataset(model_actions_fn=extra_after)
    report = hts.score_rows(
        rows, held_out=True, seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS, cases_fn=_fake_cases
    )
    for p in hts.EXPECTED_POLICIES:
        assert report["gates"][f"{p}:feedback"]["pass"] is True


def test_reject_field_tamper():
    rows = _make_dataset()
    rows[0]["reads"] += 1
    with pytest.raises(ValueError, match="reads mismatch"):
        hts.score_rows(
            rows, held_out=True, seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS, cases_fn=_fake_cases
        )


def test_reject_missing_row():
    rows = _make_dataset()[:-1]
    with pytest.raises(ValueError, match="missing 1 rows"):
        hts.score_rows(
            rows, held_out=True, seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS, cases_fn=_fake_cases
        )


def test_reject_duplicate_row():
    rows = _make_dataset()
    rows.append(dict(rows[0]))
    with pytest.raises(ValueError, match="duplicate row"):
        hts.score_rows(
            rows, held_out=True, seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS, cases_fn=_fake_cases
        )


def test_reject_trailing_action():
    rows = _make_dataset()
    rows[0]["actions"] = rows[0]["actions"] + [hts.ABSTAIN]
    with pytest.raises(ValueError, match="trailing actions"):
        hts.score_rows(
            rows, held_out=True, seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS, cases_fn=_fake_cases
        )


def test_reject_truncated_trace():
    rows = _make_dataset()
    rows[0]["actions"] = rows[0]["actions"][:-1]
    rows[0]["outcomes"] = rows[0]["outcomes"][:-1]
    with pytest.raises(ValueError, match="truncated trace"):
        hts.score_rows(
            rows, held_out=True, seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS, cases_fn=_fake_cases
        )


def test_reject_paired_action_mismatch_before_obs_diff():
    cases = list(_fake_cases(DEV_SEED, DEV_N, DEV_DELAYS))
    world_by_key = {tuple(k): w for k, w in cases}
    rows: List[Dict] = []
    for key, world in cases:
        i, d, s, mode = key
        acts = _probe_actions(d, s, mode)
        if i == 0 and d == 1 and s == 0 and mode == "shallow_miss":
            # Diverge at probe 1 by abstaining instead of inspecting.
            acts = _refuse_actions(d, s, mode)
        rows.append(_build_row("rotated_2901", "feedback", key, world, acts))
    with pytest.raises(ValueError, match="paired action mismatch"):
        hts.score_rows(
            rows, held_out=False, seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS, cases_fn=_fake_cases
        )


def test_cli_refuses_overwrite(tmp_path: Path):
    rows_file = tmp_path / "rows.jsonl"
    rows_file.write_text("", encoding="utf-8")
    out_file = tmp_path / "out.json"
    out_file.write_text("{}", encoding="utf-8")
    rc = hts.main(["--rows", str(rows_file), "--out", str(out_file)])
    assert rc == 2
