"""CPU-only mock tests for experiments.compact_raw (J674)."""
from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments import compact_raw, predictive_fit


class _FakeWorld:
    def __init__(self, vec_dim: int = 4, seq_len: int = 6):
        self.vec_dim = vec_dim
        self.seq_len = seq_len
        self.calls = []
        self.last_returned = None

    def build(self, seeds, delays, layouts):
        self.calls.append((list(seeds), list(delays), list(layouts)))
        rows = []
        for s in seeds:
            for d in delays:
                for l in layouts:
                    for o in (0, 1):
                        rows.append((int(s), int(d), int(l), int(o)))
        n = len(rows)
        x = np.zeros((n, self.seq_len, self.vec_dim), dtype=np.float32)
        mask = np.zeros((n, self.seq_len), dtype=bool)
        future = np.zeros((n, 2, self.vec_dim), dtype=np.float32)
        goals = np.zeros((n, 2, self.vec_dim), dtype=np.float32)
        labels = np.zeros((n, 2), dtype=np.int32)
        seed_arr = np.zeros((n,), dtype=np.int32)
        delay_arr = np.zeros((n,), dtype=np.int32)
        layout_arr = np.zeros((n,), dtype=np.int32)
        order_arr = np.zeros((n,), dtype=np.int32)

        for i, (s, d, l, o) in enumerate(rows):
            active_len = 2 + d + 1  # start, p0, p1, `d` neutrals
            for t in range(active_len):
                x[i, t] = np.float32((i + 1) * 10 + t + 1)
                mask[i, t] = True
            future[i] = np.float32(i + 0.5)
            goals[i] = np.float32(i + 0.25)
            labels[i] = np.array([o, 1 - o], dtype=np.int32)
            seed_arr[i] = s
            delay_arr[i] = d
            layout_arr[i] = l
            order_arr[i] = o

        out = {
            "x": x,
            "mask": mask,
            "future": future,
            "goals": goals,
            "labels": labels,
            "seed": seed_arr,
            "delay": delay_arr,
            "layout": layout_arr,
            "order": order_arr,
        }
        self.last_returned = {k: v.copy() for k, v in out.items()}
        return out


class _FakePredictive:
    def init(self, key, width: int):
        w = jnp.ones((width,), dtype=jnp.float32) * 0.1
        b = jnp.zeros((1,), dtype=jnp.float32)
        return {"w": w, "b": b}

    def initial_target(self, params):
        return {k: jnp.array(v) for k, v in params.items()}

    def update_target(self, target, params, decay: float):
        return {
            k: decay * target[k] + (1.0 - decay) * params[k]
            for k in params
        }

    def loss(self, params, target, batch, key, arm: str):
        assert arm == "jepa"
        return jnp.mean(params["w"] ** 2) + jnp.mean(params["b"] ** 2) + 0.0 * jnp.mean(batch["x"])


def test_raw_wait_world_plain_and_augmented_no_mutation():
    base = _FakeWorld()
    plain_w = compact_raw.make_world("plain", base_world=base)
    aug_w = compact_raw.make_world("augmented", base_world=base)

    plain = plain_w.build([598000, 598001], [1, 2], [0])
    plain_snap = {k: v.copy() for k, v in base.last_returned.items()}
    aug = aug_w.build([598000, 598001], [1, 2], [0])

    # Base world outputs were not mutated.
    for k in plain_snap:
        np.testing.assert_array_equal(base.last_returned[k], plain_snap[k])

    # Paired metadata and target arrays match exactly.
    for k in ("future", "goals", "labels", "seed", "delay", "layout", "order"):
        np.testing.assert_array_equal(plain[k], aug[k])

    # Shape extends by 2 steps for augmented only.
    assert plain["x"].shape == (8, 6, 4)
    assert aug["x"].shape == (8, 8, 4)

    for i in range(len(plain["delay"])):
        d = int(plain["delay"][i])
        l = int(plain["layout"][i])
        active_len = int(np.sum(plain["mask"][i]))
        np.testing.assert_array_equal(aug["x"][i, :active_len], plain["x"][i, :active_len])
        np.testing.assert_array_equal(aug["mask"][i, :active_len], plain["mask"][i, :active_len])
        if l == 0 and d == 2:
            assert int(np.sum(aug["mask"][i])) == active_len + 2
            np.testing.assert_array_equal(aug["x"][i, active_len], plain["x"][i, active_len - 1])
            np.testing.assert_array_equal(aug["x"][i, active_len + 1], plain["x"][i, active_len - 1])
            assert bool(aug["mask"][i, active_len])
            assert bool(aug["mask"][i, active_len + 1])
        else:
            # Delay 1 is zero-padded and masked False.
            assert int(np.sum(aug["mask"][i])) == active_len
            np.testing.assert_array_equal(aug["x"][i, active_len:], 0.0)
            assert not np.any(aug["mask"][i, active_len:])


def test_run_compact_raw_mock_fit_and_batch_hashes(tmp_path: Path):
    out_dir = tmp_path / "run"
    fake_world = _FakeWorld()
    fake_pred = _FakePredictive()

    res = compact_raw.run_compact_raw(
        out_dir,
        width=38,
        seeds=(11, 12, 13),
        steps=2,
        batch_size=4,
        train_seed_start=598000,
        train_seed_end=598003,
        predictive=fake_pred,
        world=fake_world,
        predictive_fit=predictive_fit,
    )

    assert res["n_train_match"] is True
    assert res["batch_hashes_match"] is True

    for variant in ("plain", "augmented"):
        metrics_path = out_dir / variant / "metrics.json"
        assert metrics_path.is_file()
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert metrics["config"]["arms"] == ["jepa"]
        assert metrics["config"]["width"] == 38
        assert metrics["config"]["seeds"] == [11, 12, 13]
        assert metrics["config"]["precision"] == "highest"
        assert "supervised" not in metrics["runs"]
        for seed in (11, 12, 13):
            ckpt = out_dir / variant / "jepa" / f"{seed}.npz"
            assert ckpt.is_file()

    plain_m = json.loads((out_dir / "plain" / "metrics.json").read_text(encoding="utf-8"))
    aug_m = json.loads((out_dir / "augmented" / "metrics.json").read_text(encoding="utf-8"))
    assert plain_m["n_train"] == aug_m["n_train"]
    assert plain_m["batch_hashes"] == aug_m["batch_hashes"]

    # Refuse overwrite.
    with pytest.raises(FileExistsError):
        compact_raw.run_compact_raw(
            out_dir,
            steps=1,
            batch_size=2,
            predictive=fake_pred,
            world=fake_world,
            predictive_fit=predictive_fit,
        )
