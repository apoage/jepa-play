"""Can prediction learn a composable state without dial labels in its loss?

Run python -m experiments.dial_encoder under the local lease. Compare a
nonlinear encoder trained for next-state prediction to its frozen initialization
with fitted linear transitions. Give both the same linear readout fit on known
states only. Pass if every seed reaches 90% on eight moves and the mean beats
initialization by 10 points. Also report one move and readout without dynamics.
"""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments import dials as d

CONFIG = dict(seeds=[0, 1, 2], steps=3000, rate=0.003, latent=8, width=32,
              whitening=1.0, ridge=d.RIDGE, horizon=d.STEPS, sensor_seed=14)
KNOWN = [s for s in d.STATES if s[0] != s[1]]


def sensors():
    # 64 fixed, mixed sensor channels. The two signals add before the nonlinearity.
    mixing = np.random.default_rng(CONFIG["sensor_seed"]).standard_normal((2*d.N, 64))
    return np.tanh(np.asarray([d.encode(s) for s in d.STATES]) @ mixing).astype(np.float32)


def edges():
    return np.array([(KNOWN.index(x), d.ACTIONS.index(a), KNOWN.index(y))
                     for a in d.ACTIONS for x, y in d.examples(a)])


def encode(p, x):
    return jnp.tanh(x @ p["in"]) @ p["out"]


def objective(p, x, transitions, constrain=False):
    src, action, dst = transitions.T
    z = encode(p, x)
    # Express actions about the empirical center so the map can translate states.
    z = z - z.mean(0)
    if constrain:
        # Diagnostic only. Whiten known observations before scoring transitions.
        lower = jnp.linalg.cholesky(z.T @ z / len(x) + 1e-5*jnp.eye(z.shape[1]))
        z = jax.lax.linalg.triangular_solve(lower, z.T, left_side=True, lower=True).T
    prediction = jnp.einsum("bi,bij->bj", z[src], p["maps"][action])
    prediction_loss = jnp.mean((prediction - z[dst])**2)
    cov = z.T @ z / len(x)
    return prediction_loss + CONFIG["whitening"] * jnp.mean((cov - jnp.eye(cov.shape[0]))**2)


@jax.jit(static_argnames=("constrain",))
def train(params, x, transitions, constrain=False):
    optimizer = optax.adam(CONFIG["rate"])

    def update(_, carry):
        p, state = carry
        g = jax.grad(objective)(p, x, transitions, constrain)
        updates, state = optimizer.update(g, state, p)
        return optax.apply_updates(p, updates), state

    return jax.lax.fori_loop(0, CONFIG["steps"], update, (params, optimizer.init(params)))[0]


def solve(x, y):
    return jnp.linalg.solve(x.T @ x + d.RIDGE*jnp.eye(x.shape[1]), x.T @ y)


def evaluate(params, known, novel, transitions):
    z = encode(params, known)
    center = z.mean(0)
    z = z - center
    start = encode(params, novel) - center
    labels = jnp.array([d.encode(s) for s in KNOWN])
    readout = solve(z, labels - labels.mean(0))
    # Refit both arms by the same least-squares rule to isolate encoder quality.
    maps = []
    for a in range(len(d.ACTIONS)):
        src, _, dst = transitions[transitions[:, 1] == a].T
        maps.append(solve(z[src], z[dst]))
    maps = np.array(maps)
    readout, bias = np.array(readout), np.array(labels.mean(0))
    scores = {"covariance_eigenvalues": np.linalg.eigvalsh(np.asarray(z).astype(float).T @ np.asarray(z) / len(z)).round(7).tolist()}
    for split, states, initial in [('known', KNOWN, z), ('novel', [(i,i) for i in range(d.N)], start)]:
        current, truth = np.array(initial), states
        for t in range(d.STEPS+1):
            if t in (0, 1, d.STEPS):
                guesses = current @ readout + bias
                scores[f'{split}_{t}'] = float(np.mean([d.decode(row) == target for row, target in zip(guesses, truth)]))
            if t < d.STEPS:
                current = np.concatenate([current @ m for m in maps])
                truth = [d.step(s, a) for a in d.ACTIONS for s in truth]
    return scores


def main():
    observations = sensors()
    known = observations[[d.STATES.index(s) for s in KNOWN]]
    novel = observations[::d.N+1]
    transitions = edges()
    results = []
    for seed in CONFIG["seeds"]:
        i, o = jax.random.split(jax.random.key(seed))
        w, k = CONFIG["width"], CONFIG["latent"]
        p = {"in": jax.random.normal(i, (64, w))/8, "out": jax.random.normal(o, (w, k))/jnp.sqrt(w),
             "maps": jnp.stack([jnp.eye(k)]*len(d.ACTIONS))}
        fitted = train(p, known, transitions)
        whitened = train(p, known, transitions, constrain=True)
        results.append(dict(seed=seed, whitened=evaluate(whitened, known, novel, transitions), initial=evaluate(p, known, novel, transitions),
                            trained=evaluate(fitted, known, novel, transitions),
                            loss=float(objective(fitted, known, transitions))))
    out = dict(config=CONFIG, goal="exact final pair after ordered tick/swap actions", results=results)
    text = json.dumps(out, indent=2)
    print(text)
    (Path(__file__).resolve().parents[1] / "notes/results/dial-encoder.json").write_text(text+"\n")


if __name__ == "__main__":
    main()
