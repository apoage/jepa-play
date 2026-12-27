"""Tests for J473-choice-edit-score using tiny fabricated traces."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from experiments import choice_edit_score as ces
from experiments import state_carry_score as scs


class _FakeEnv:
    def __init__(self, world: Tuple[int, int, int, int, str]) -> None:
        self._world = world
        self._step = 0

    def reset(self) -> np.ndarray:
        self._step = 0
        seed, delay, order, goal, mode = self._world
        return np.array([seed % 100, delay, order, goal, int(mode == "clean"), 0], dtype=np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        self._step += 1
        seed, delay, order, goal, mode = self._world
        obs = np.array(
            [seed % 100, delay, order, goal, int(mode == "clean"), self._step + action * 0.1],
            dtype=np.float32,
        )
        return obs, 0.0, False


def _fake_make_world(seed: int, delay: int, order: int, goal: int, mode: str) -> Tuple[int, int, int, int, str]:
    return (int(seed), int(delay), int(order), int(goal), str(mode))


def _fake_encode(obs: np.ndarray, prev_action: Optional[int], arm: str) -> np.ndarray:
    _ = arm
    out = np.zeros(ces.PACK_DIM, dtype=np.float32)
    out[: len(obs)] = obs
    out[-1] = -1.0 if prev_action is None else float(prev_action)
    return out


def _state_vec(b: int, a: int, seed_tag: float = 0.0) -> np.ndarray:
    v = np.zeros(ces.STATE_DIM, dtype=np.float32)
    v[0] = float(b)
    v[1] = float(a)
    v[2] = float(seed_tag)
    return v


def _recompute_inputs(
    seed: int, delay: int, order: int, goal: int, mode: str, actions: List[int]
) -> List[str]:
    env = _FakeEnv(_fake_make_world(seed, delay, order, goal, mode))
    obs = env.reset()
    prev: Optional[int] = None
    hashes: List[str] = []
    for i, act in enumerate(actions):
        hashes.append(scs.sha256_f32(_fake_encode(obs, prev, "feedback")))
        if i < len(actions) - 1:
            obs, _, _ = env.step(act)
            prev = act
    return hashes


def _build_grid(
    tmp_path: Path,
    *,
    policy: str = "p0",
    seeds: Tuple[int, ...] = (1402,),
    delays: Tuple[int, ...] = (1,),
    orders: Tuple[int, ...] = (0, 1),
    goals: Tuple[int, ...] = (0,),
    modes: Tuple[str, ...] = ("offline_gap", "clean"),
    plus_succeeds: bool = True,
    minus_hits_target: bool = False,
    whole_hits_target: bool = False,
    fail_receiver_prefix_for: Optional[Tuple[int, int, int, int, str]] = None,
) -> Path:
    rows: List[Dict[str, Any]] = []
    for s in seeds:
        for d in delays:
            for o in orders:
                for g in goals:
                    for m in modes:
                        b = ces.winning_side(o, g)
                        a = ces.availability_bit(m)
                        r_fail = fail_receiver_prefix_for == (s, d, o, g, m)
                        # Make receiver state depend on (b, a, s) cleanly so unique used states exist.
                        r_vec = None if r_fail else _state_vec(b, a, float(s % 1000))
                        for arm in ces.ARMS:
                            tb, ta = ces.target_bits(o, g, m, arm)
                            if arm == "natural":
                                src_vec = None
                                dst_vec = None
                                src_actions: List[int] = []
                                dst_actions: List[int] = []
                                used_vec = r_vec
                                if r_fail:
                                    actions = [0]
                                else:
                                    actions = ces.expected_actions(d, b, a)
                            else:
                                axis, op = ces.arm_axis_and_op(arm)
                                assert axis is not None
                                src_spec, dst_spec = ces.donor_pair_specs(s, d, o, g, m, axis)
                                src_b = ces.winning_side(src_spec[2], src_spec[3])
                                src_a = ces.availability_bit(src_spec[4])
                                dst_b = ces.winning_side(dst_spec[2], dst_spec[3])
                                dst_a = ces.availability_bit(dst_spec[4])
                                src_vec = _state_vec(src_b, src_a, float(src_spec[0] % 1000) * 0.001)
                                dst_vec = _state_vec(dst_b, dst_a, float(dst_spec[0] % 1000) * 0.001)
                                src_actions = [1, 1, 1]
                                dst_actions = [1, 1, 1]
                                if r_fail:
                                    used_vec = None
                                    actions = [0]
                                else:
                                    delta = np.float32(1.0) * (dst_vec - src_vec)
                                    if op == "plus":
                                        used_vec = r_vec + delta
                                        hit_b, hit_a = (tb, ta) if plus_succeeds else (b, a)
                                    elif op == "minus":
                                        used_vec = r_vec - delta
                                        hit_b, hit_a = (tb, ta) if minus_hits_target else (b, a)
                                    else:
                                        used_vec = dst_vec
                                        hit_b, hit_a = (tb, ta) if whole_hits_target else (1 - b, 1 - a)
                                    actions = ces.expected_actions(d, hit_b, hit_a)

                            inputs = _recompute_inputs(s, d, o, g, m, actions)
                            rows.append(
                                {
                                    "policy": policy,
                                    "seed": s,
                                    "delay": d,
                                    "order": o,
                                    "goal": g,
                                    "mode": m,
                                    "arm": arm,
                                    "actions": actions,
                                    "inputs": inputs,
                                    "receiver": None if r_vec is None else [float(x) for x in r_vec],
                                    "source": None if src_vec is None else [float(x) for x in src_vec],
                                    "destination": None if dst_vec is None else [float(x) for x in dst_vec],
                                    "used": None if used_vec is None else [float(x) for x in used_vec],
                                    "source_actions": src_actions,
                                    "destination_actions": dst_actions,
                                }
                            )

    path = tmp_path / "archive.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return path


def test_donor_pair_specs_invert_both_for_destination() -> None:
    s, d, o, g, m = 1402, 3, 1, 0, "clean"
    b = ces.winning_side(o, g)
    a = ces.availability_bit(m)

    src_s, dst_s = ces.donor_pair_specs(s, d, o, g, m, "side")
    assert src_s[0] == s + 1000 and dst_s[0] == s + 1000
    assert src_s[3] == 1 - g and dst_s[3] == 1 - g
    assert (ces.winning_side(src_s[2], src_s[3]), ces.availability_bit(src_s[4])) == (b, 1 - a)
    assert (ces.winning_side(dst_s[2], dst_s[3]), ces.availability_bit(dst_s[4])) == (1 - b, 1 - a)

    src_a, dst_a = ces.donor_pair_specs(s, d, o, g, m, "availability")
    assert (ces.winning_side(src_a[2], src_a[3]), ces.availability_bit(src_a[4])) == (1 - b, a)
    assert (ces.winning_side(dst_a[2], dst_a[3]), ces.availability_bit(dst_a[4])) == (1 - b, 1 - a)


def test_score_archive_passing_grid(tmp_path: Path) -> None:
    archive = _build_grid(tmp_path)
    result = ces.score_archive(
        archive,
        policies=("p0",),
        seeds=(1402,),
        delays=(1,),
        orders=(0, 1),
        goals=(0,),
        modes=("offline_gap", "clean"),
        make_world_fn=_fake_make_world,
        env_cls=_FakeEnv,
        encode_fn=_fake_encode,
    )
    assert result["experiment"] == "J473-choice-edit-score"
    assert result["rows_total"] == 28
    assert result["all_gates_pass"] is True
    cell = result["summary"]["p0"]["1"]
    assert cell["natural"]["joint"] == 4
    assert cell["costs"] == result["costs"]
    assert cell["costs"]["cached_donor_decisions"] == 4 * 3
    for counts in cell["per_arm"].values():
        assert counts["receiver_decisions"] == 4 * 7
    for metric in ("receiver_decisions", "read_requests"):
        assert sum(a[metric] for a in cell["per_arm"].values()) == cell["costs"][metric]
    assert cell["axes"]["side"]["paired"] == {"ok": 2, "total": 2, "acc": 1.0}
    assert cell["axes"]["availability"]["paired"] == {"ok": 2, "total": 2, "acc": 1.0}
    assert cell["axes"]["side"]["gains"]["vs_natural"] == 1.0
    assert cell["axes"]["side"]["gains"]["vs_minus"] == 1.0
    assert cell["axes"]["side"]["gains"]["vs_whole"] == 1.0
    assert result["costs"]["executed_reads"] == 0


def test_score_archive_fails_when_minus_matches_plus(tmp_path: Path) -> None:
    archive = _build_grid(tmp_path, minus_hits_target=True)
    result = ces.score_archive(
        archive,
        policies=("p0",),
        seeds=(1402,),
        delays=(1,),
        orders=(0, 1),
        goals=(0,),
        modes=("offline_gap", "clean"),
        make_world_fn=_fake_make_world,
        env_cls=_FakeEnv,
        encode_fn=_fake_encode,
    )
    assert result["all_gates_pass"] is False
    assert result["summary"]["p0"]["1"]["axes"]["side"]["gates"]["gain_vs_minus_ge_20pp"] is False
    assert result["summary"]["p0"]["1"]["axes"]["availability"]["gates"]["gain_vs_minus_ge_20pp"] is False


def test_score_archive_counts_prefix_failures_in_denominator(tmp_path: Path) -> None:
    archive = _build_grid(tmp_path, fail_receiver_prefix_for=(1402, 1, 0, 0, "clean"))
    result = ces.score_archive(
        archive,
        policies=("p0",),
        seeds=(1402,),
        delays=(1,),
        orders=(0, 1),
        goals=(0,),
        modes=("offline_gap", "clean"),
        make_world_fn=_fake_make_world,
        env_cls=_FakeEnv,
        encode_fn=_fake_encode,
    )
    assert result["all_gates_pass"] is False
    cell = result["summary"]["p0"]["1"]
    assert cell["natural"]["joint"] == 3
    assert cell["axes"]["side"]["plus"]["joint"] == 3
    assert cell["axes"]["side"]["paired"]["ok"] == 1


def test_score_archive_rejects_bad_algebra(tmp_path: Path) -> None:
    archive = _build_grid(tmp_path)
    lines = archive.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        row = json.loads(line)
        if row["arm"] == "side_plus":
            row["used"][0] += 0.25
            lines[i] = json.dumps(row)
            break
    archive.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="FP32 algebra"):
        ces.score_archive(
            archive,
            policies=("p0",),
            seeds=(1402,),
            delays=(1,),
            orders=(0, 1),
            goals=(0,),
            modes=("offline_gap", "clean"),
            make_world_fn=_fake_make_world,
            env_cls=_FakeEnv,
            encode_fn=_fake_encode,
        )


def test_score_archive_rejects_extra_field(tmp_path: Path) -> None:
    archive = _build_grid(tmp_path)
    lines = archive.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[0])
    row["extra"] = 1
    lines[0] = json.dumps(row)
    archive.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="field mismatch"):
        ces.score_archive(
            archive,
            policies=("p0",),
            seeds=(1402,),
            delays=(1,),
            orders=(0, 1),
            goals=(0,),
            modes=("offline_gap", "clean"),
            make_world_fn=_fake_make_world,
            env_cls=_FakeEnv,
            encode_fn=_fake_encode,
        )


def test_cli_refuses_overwrite(tmp_path: Path) -> None:
    existing = tmp_path / "out.json"
    existing.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        ces.main(["--rows", str(tmp_path / "missing.jsonl"), "--out", str(existing)])
