"""Unit tests for J472 choice_edit runner and archive scorer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Tuple

import jax.numpy as jnp
import numpy as np
import pytest
from experiments import choice_edit_score

from experiments import choice_edit as ce


class _FakeEnv:
    def __init__(self, world: Mapping[str, Any]):
        self.world = world
        self.t = 0

    def reset(self) -> np.ndarray:
        self.t = 0
        return self._obs()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        self.t += 1
        return self._obs(), 0.0, False

    def _obs(self) -> np.ndarray:
        return np.array(
            [
                float(self.world["seed"]),
                float(self.world["delay"]),
                float(self.world["order"]),
                float(self.world["goal"]),
                float(self.world["mode"] == "clean"),
                float(self.t),
            ],
            dtype=np.float32,
        )


def _fake_make_world(seed: int, delay: int, order: int, goal: int, mode: str) -> dict:
    return {"seed": seed, "delay": delay, "order": order, "goal": goal, "mode": mode}


def _fake_encode(obs: np.ndarray, prev_action: Any, arm: str) -> np.ndarray:
    vec = np.zeros(ce.PACK_DIM, dtype=np.float32)
    vec[: len(obs)] = obs
    vec[10] = -1.0 if prev_action is None else float(prev_action)
    return vec


def _make_two_bit_step_fn(fail_on_seed: int | None = None):
    """Fake controller storing (side, avail) in state[0:2] and step count in state[2].

    Uses nonzero h0 (e.g. h0[3] = 0.5) to confirm nonzero h0 is passed through.
    """

    def step_fn(params: Mapping[str, Any], x: jnp.ndarray, state: jnp.ndarray):
        x_np = np.asarray(x, dtype=np.float32)
        s_np = np.asarray(state, dtype=np.float32)
        seed = int(round(float(x_np[0])))
        delay = int(round(float(x_np[1])))
        order = int(round(float(x_np[2])))
        goal = int(round(float(x_np[3])))
        avail = int(round(float(x_np[4])))
        t = int(round(float(x_np[5])))
        side = order ^ goal

        logits = np.zeros(7, dtype=np.float32)
        next_s = s_np.copy()

        if fail_on_seed is not None and seed == fail_on_seed and t == 1:
            logits[3] = 10.0  # break prefix at t=1
            return jnp.asarray(logits), jnp.asarray(next_s)

        if t < 3:
            # Write (side, avail) into state[0:2] at end of prefix (t=2).
            if t == 2:
                next_s[0] = float(side)
                next_s[1] = float(avail)
                next_s[2] = 0.0
            logits[ce.INSPECT_0] = 10.0
            return jnp.asarray(logits), jnp.asarray(next_s)

        # Post-prefix: read ONLY from state[0:2] (two-bit register).
        reg_b = int(round(float(s_np[0])))
        reg_a = int(round(float(s_np[1])))
        post_t = t - 3
        if post_t < delay:
            logits[ce.INSPECT_0] = 10.0
        elif post_t == delay:
            logits[ce.INSPECT_0 + (1 if reg_b == 1 else 0)] = 10.0
        elif post_t == delay + 1:
            logits[ce.INSPECT_0] = 10.0
        else:
            logits[5 + (1 if reg_a == 1 else 0)] = 10.0
        return jnp.asarray(logits), jnp.asarray(next_s)

    return step_fn


def _nonzero_policies(names=("rotated_2901",)):
    out = {}
    for name in names:
        h0 = np.zeros(ce.STATE_DIM, dtype=np.float32)
        h0[3] = 0.5  # nonzero h0
        out[name] = {"h0": jnp.asarray(h0)}
    return out


def test_donor_pair_specs_invert_both_bits():
    for order in (0, 1):
        for goal in (0, 1):
            for mode in ("offline_gap", "clean"):
                b = order ^ goal
                a = int(mode == "clean")
                for axis in ("side", "availability"):
                    src, dst = ce.donor_pair_specs(1402, 1, order, goal, mode, axis)
                    assert src[0] == 2402 and dst[0] == 2402
                    assert src[3] == 1 - goal and dst[3] == 1 - goal
                    dst_b = dst[2] ^ dst[3]
                    dst_a = int(dst[4] == "clean")
                    assert (dst_b, dst_a) == (1 - b, 1 - a)
                    src_b = src[2] ^ src[3]
                    src_a = int(src[4] == "clean")
                    if axis == "side":
                        assert (src_b, src_a) == (b, 1 - a)
                    else:
                        assert (src_b, src_a) == (1 - b, a)


def test_run_eval_and_score_archive_two_bit_register_passes(tmp_path: Path):
    out_path = tmp_path / "choice_edit.jsonl"
    policies = _nonzero_policies()
    seeds = (1402, 1403)
    delays = (1, 3)

    rows = ce.run_eval(
        policies,
        out_path,
        seeds=seeds,
        delays=delays,
        step_fn=_make_two_bit_step_fn(),
        make_world_fn=_fake_make_world,
        env_cls=_FakeEnv,
        encode_fn=_fake_encode,
    )
    assert len(rows) == 1 * 2 * 2 * 2 * 2 * 2 * 7

    # Nonzero h0 carried into receiver state.
    assert rows[0]["receiver"][3] == pytest.approx(0.5)

    # Exact schema keys.
    for r in rows:
        assert tuple(r.keys()) == ce.EXPECTED_ROW_FIELDS

    # Exclusive output refusal.
    with pytest.raises(FileExistsError):
        ce.run_eval(
            policies,
            out_path,
            seeds=seeds,
            delays=delays,
            step_fn=_make_two_bit_step_fn(),
            make_world_fn=_fake_make_world,
            env_cls=_FakeEnv,
            encode_fn=_fake_encode,
        )

    score = choice_edit_score.score_archive(
        out_path,
        policies=("rotated_2901",),
        seeds=seeds,
        delays=delays,
        make_world_fn=_fake_make_world,
        env_cls=_FakeEnv,
        encode_fn=_fake_encode,
    )
    assert score["all_gates_pass"] is True
    assert score["rows_total"] == len(rows)
    assert score["costs"]["executed_reads"] == 0


def test_prefix_failure_records_donors_and_nulls(tmp_path: Path):
    out_path = tmp_path / "prefix_fail.jsonl"
    policies = _nonzero_policies()
    seeds = (1402,)
    delays = (1,)

    # Receiver fails at t=1 on seed 1402; donors (seed 2402) still succeed.
    rows = ce.run_eval(
        policies,
        out_path,
        seeds=seeds,
        delays=delays,
        step_fn=_make_two_bit_step_fn(fail_on_seed=1402),
        make_world_fn=_fake_make_world,
        env_cls=_FakeEnv,
        encode_fn=_fake_encode,
    )
    for r in rows:
        assert r["receiver"] is None
        assert r["used"] is None
        assert r["actions"] == [1, 3]
        if r["arm"] == "natural":
            assert r["source"] is None and r["destination"] is None
            assert r["source_actions"] == [] and r["destination_actions"] == []
        else:
            # Both donor prefixes obtained even though receiver failed.
            assert r["source"] is not None and r["destination"] is not None
            assert r["source_actions"] == [1, 1, 1]
            assert r["destination_actions"] == [1, 1, 1]

    score = choice_edit_score.score_archive(
        out_path,
        policies=("rotated_2901",),
        seeds=seeds,
        delays=delays,
        make_world_fn=_fake_make_world,
        env_cls=_FakeEnv,
        encode_fn=_fake_encode,
    )
    assert score["all_gates_pass"] is False


def test_score_archive_rejects_tampered_used_state(tmp_path: Path):
    out_path = tmp_path / "tampered.jsonl"
    policies = _nonzero_policies()
    ce.run_eval(
        policies,
        out_path,
        seeds=(1402,),
        delays=(1,),
        step_fn=_make_two_bit_step_fn(),
        make_world_fn=_fake_make_world,
        env_cls=_FakeEnv,
        encode_fn=_fake_encode,
    )
    lines = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for obj in lines:
        if obj["arm"] == "side_plus":
            obj["used"][0] += 1.0
            break
    tampered = tmp_path / "tampered2.jsonl"
    tampered.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="exact FP32 algebra"):
        choice_edit_score.score_archive(
            tampered,
            policies=("rotated_2901",),
            seeds=(1402,),
            delays=(1,),
            make_world_fn=_fake_make_world,
            env_cls=_FakeEnv,
            encode_fn=_fake_encode,
        )
