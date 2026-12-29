"""One verification choice, complete enumeration of the small input domain."""
import argparse
from functools import partial
import jax
import numpy as np
from experiments import effect_choice_world as world, effect_predictor as model


def tables():
    x, y = world.make(826, 1024)
    _, idx = np.unique(x, axis=0, return_index=True)
    assert len(idx) == 16
    same = x[idx, 0, 2] == x[idx, 1, 2]
    return [(x[i], y[i]) for i in (idx[same], idx[~same])]


def run(dev):
    if jax.default_backend() != "gpu" or len(jax.devices()) != 1:
        raise RuntimeError("one leased device required")
    train, held = tables()
    for arm in ("forecast", "direct", "shuffled"):
        update = jax.jit(partial(model.step, arm=arm))
        for seed in ([7] if dev else [11, 12, 13]):
            state = model.init(seed)
            rng = np.random.default_rng(831000 + seed)
            for step in range(1, 201):
                idx = rng.integers(8, size=64)
                a = rng.integers(2, size=64, dtype=np.int32)
                state, loss = update(state, train[0][idx], train[1][idx], a)
                if step not in (25, 200):
                    continue
                for name, (x, y) in [("train", train)] + ([] if dev else [("held", held)]):
                    logits, z = model.infer(state, x)
                    swapped, _ = model.infer(state, x, ablate=True)
                    assert all(np.isfinite(v).all() for v in (loss, logits, z, swapped))
                    target = world.conflict_index(y)
                    wins = [int((np.asarray(v).argmin(1) == target).sum()) for v in (logits, swapped)]
                    print(arm, seed, step, name, *wins, float(np.std(np.asarray(z), axis=(0, 1)).mean()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true")
    with jax.default_matmul_precision("highest"):
        run(parser.parse_args().dev)
