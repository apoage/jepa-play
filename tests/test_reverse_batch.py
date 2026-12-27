"""DEV tests for experiments/reverse_batch.py (seed=1402, n=1, injected base)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments import branch_clock, branch_env, feedback_batch, reverse_batch, revise_world


DEV_SEED = 1402
DEV_N = 1
MAX_LEN = 13


def _make_injected_base(*, seed: int = DEV_SEED, n: int = DEV_N) -> dict[str, np.ndarray]:
    """Build a small valid base batch with all n*12 task0 rows plus 2 unaffected rows."""
    cases = list(revise_world.cases(seed=seed, n=n, delays=(1, 2)))
    n_rep = len(cases)
    n_rows = n_rep + 2

    obs = np.zeros((n_rows, MAX_LEN, 78), dtype=np.float32)
    actions = np.zeros((n_rows, MAX_LEN), dtype=np.int32)
    valid = np.zeros((n_rows, MAX_LEN), dtype=bool)
    reset = np.zeros((n_rows, MAX_LEN), dtype=bool)
    keys = np.zeros((n_rows, 7), dtype=np.int32)

    for r, ((i, d, s, kind), world) in enumerate(cases):
        fork_id = revise_world.fork_node_for_delay(d)
        env = branch_env.BranchEnv(
            world,
            max_ops=revise_world.budget_for_delay(d),
            extra_forks=frozenset({fork_id}),
        )
        raw_obs = env.reset()
        prev = None
        for t, act in enumerate(revise_world.expert_actions(d, s, kind)):
            packed = np.asarray(branch_clock.pack(raw_obs), dtype=np.float32)
            obs[r, t] = feedback_batch.encode(packed, prev, "feedback")
            actions[r, t] = int(act)
            valid[r, t] = True
            raw_obs, _out, _done = env.step(int(act))
            prev = int(act)
        # Mark a distinctive reset pattern to confirm preservation.
        reset[r, 0] = (r % 2 == 0)
        keys[r] = (0, i, d, s, kind, 0, 0)

    # Unaffected row 1: task 0 with i >= n
    r1 = n_rep
    obs[r1, 0, 0] = 0.25
    actions[r1, 0] = 1
    valid[r1, 0] = True
    reset[r1, 1] = True
    keys[r1] = (0, 3000, 1, 0, 30, 0, 0)

    # Unaffected row 2: task 1
    r2 = n_rep + 1
    obs[r2, 0, 1] = -0.5
    actions[r2, 0] = 2
    valid[r2, 0] = True
    reset[r2, 0] = True
    keys[r2] = (1, 0, 1, 0, 0, 0, 0)

    return {
        "obs": obs,
        "actions": actions,
        "valid": valid,
        "reset": reset,
        "keys": keys,
    }


def test_training_batch_replaces_only_target_rows_and_preserves_invariants():
    base = _make_injected_base(seed=DEV_SEED, n=DEV_N)
    base_snapshot = {k: np.array(v, copy=True) for k, v in base.items()}

    out = reverse_batch.training_batch(base=base, seed=DEV_SEED, n=DEV_N)

    # Base must not be mutated.
    for k in base_snapshot:
        assert np.array_equal(base[k], base_snapshot[k])

    # Dtypes, shapes, keys, and resets preserved exactly.
    for k in ("obs", "actions", "valid", "reset", "keys"):
        assert out[k].dtype == base_snapshot[k].dtype
        assert out[k].shape == base_snapshot[k].shape
    assert np.array_equal(out["keys"], base_snapshot["keys"])
    assert np.array_equal(out["reset"], base_snapshot["reset"])

    # Unaffected rows identical.
    n_rep = DEV_N * 2 * 2 * 3
    for k in ("obs", "actions", "valid", "reset", "keys"):
        assert np.array_equal(out[k][n_rep:], base_snapshot[k][n_rep:])

    # Replacement rows have contiguous active prefix and zero-padded tails.
    for r in range(n_rep):
        val = out["valid"][r]
        ep_len = int(np.sum(val))
        assert ep_len > 0
        assert np.all(val[:ep_len])
        assert not np.any(val[ep_len:])
        assert np.all(out["actions"][r, ep_len:] == 0)
        assert np.all(out["obs"][r, ep_len:] == 0)


def test_missing_replacement_key_raises():
    base = _make_injected_base(seed=DEV_SEED, n=DEV_N)
    base["keys"][0, 1] = 999
    with pytest.raises(ValueError, match="missing"):
        reverse_batch.training_batch(base=base, seed=DEV_SEED, n=DEV_N)


def test_duplicate_replacement_key_raises():
    base = _make_injected_base(seed=DEV_SEED, n=DEV_N)
    # Duplicate row 0 key into the last unaffected row.
    base["keys"][-1] = base["keys"][0]
    with pytest.raises(ValueError, match="Duplicate"):
        reverse_batch.training_batch(base=base, seed=DEV_SEED, n=DEV_N)


def test_tampered_nonzero_padded_action_raises():
    base = _make_injected_base(seed=DEV_SEED, n=DEV_N)
    base["actions"][0, -1] = 3
    with pytest.raises(ValueError, match="nonzero padded actions"):
        reverse_batch.training_batch(base=base, seed=DEV_SEED, n=DEV_N)


def test_tampered_nonzero_padded_obs_raises():
    base = _make_injected_base(seed=DEV_SEED, n=DEV_N)
    base["obs"][0, -1, 0] = 1.0
    with pytest.raises(ValueError, match="nonzero padded obs"):
        reverse_batch.training_batch(base=base, seed=DEV_SEED, n=DEV_N)


def test_tampered_empty_valid_raises():
    base = _make_injected_base(seed=DEV_SEED, n=DEV_N)
    base["valid"][0, :] = False
    with pytest.raises(ValueError, match="no active steps"):
        reverse_batch.training_batch(base=base, seed=DEV_SEED, n=DEV_N)


def test_failing_reverse_policy_raises(monkeypatch):
    from experiments import reverse_route

    class _BadPolicy:
        def act(self, _obs):
            return branch_env.ABSTAIN

    monkeypatch.setattr(reverse_route, "make_policy", lambda _variant: _BadPolicy())
    base = _make_injected_base(seed=DEV_SEED, n=DEV_N)
    with pytest.raises(RuntimeError, match="failed terminal validation"):
        reverse_batch.training_batch(base=base, seed=DEV_SEED, n=DEV_N)


@pytest.mark.parametrize("mutation", ["action", "input", "hole", "key"])
def test_verify_before_replacing(mutation):
    base = _make_injected_base()
    if mutation == "action":
        base["actions"][0, 0] = branch_env.ABSTAIN
    elif mutation == "input":
        base["obs"][0, 0, 0] += 1
    elif mutation == "hole":
        for name in ("obs", "actions", "valid"):
            base[name][0, 1] = 0
    else:
        base["keys"][0, 5] = 99
    with pytest.raises(ValueError):
        reverse_batch.training_batch(base=base, seed=DEV_SEED, n=DEV_N)
