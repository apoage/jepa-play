"""J447-word-match: Two-scalar synonym connector for a frozen recurrent core.

Connects nonidentical projected word vectors to a frozen core that expected
literal equality, using either an authored hard cosine threshold or two learned
logistic scalars (slope, bias) trained only on J438 synonym/canonical pairs.

All cross-module imports (``experiments.alias_inputs``, ``jepa_play.teachers``)
are lazy. No runtime teacher calls, no overwrites, no pickle.

CLI:
    python -m experiments.word_match --train PATH.npy --out NEW.npz
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np

EXPERIMENT_ID: str = "J447-word-match"
RAW_DIM: int = 384
PROJ_DIM: int = 32
OBS_DIM: int = 78
NUM_PAIRS: int = 16
HARD_THRESHOLD: float = 0.5
FIT_LR: float = 0.05
FIT_STEPS: int = 500
EPS: float = 1e-8

ARMS: Tuple[str, ...] = ("raw", "hard", "learned", "reversed")

PAIRS: Tuple[Tuple[Tuple[str, str], Tuple[str, str]], ...] = (
    (("sojourn", "stay"), ("taxi", "cab")),
    (("airplane", "aeroplane"), ("rug", "carpet")),
    (("illness", "disease"), ("shopper", "customer")),
    (("jail", "prison"), ("pants", "trousers")),
    (("baggage", "luggage"), ("attorney", "lawyer")),
    (("cellphone", "mobile"), ("error", "mistake")),
    (("candy", "sweets"), ("handbag", "purse")),
    (("vacation", "holiday"), ("elevator", "lift")),
    (("motorcycle", "motorbike"), ("odor", "smell")),
    (("photograph", "snapshot"), ("path", "trail")),
    (("engine", "motor"), ("location", "place")),
    (("parcel", "package"), ("cabin", "hut")),
    (("lady", "woman"), ("reply", "response")),
    (("sailor", "mariner"), ("bucket", "pail")),
    (("fridge", "refrigerator"), ("insect", "bug")),
    (("pupil", "student"), ("theater", "theatre")),
)


def _get_alias_inputs():
    from experiments import alias_inputs

    return alias_inputs


def _flat_words() -> list[str]:
    return [word for pair in PAIRS for entity in pair for word in entity]


def _safe_cosine(a: jax.Array, b: jax.Array) -> jax.Array:
    denom = jnp.maximum(
        jnp.linalg.norm(a) * jnp.linalg.norm(b),
        jnp.float32(EPS),
    )
    return jnp.dot(a, b) / denom


def _validate_disjoint_from_j438(words: list[str]) -> None:
    alias_inputs = _get_alias_inputs()
    j438_words = {w.lower() for w in alias_inputs._flat_words()}
    overlap = sorted({w for w in words if w.lower() in j438_words})
    if overlap:
        raise ValueError(f"Word list overlaps with J438 vocabulary: {overlap}")


def prepare(path: str | Path) -> np.ndarray:
    """Embed all 64 words once via frozen MiniLM teacher and save FP32 .npy (no overwrite)."""
    from jepa_play.teachers import embed_text

    alias_inputs = _get_alias_inputs()
    words = _flat_words()
    _validate_disjoint_from_j438(words)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        raise FileExistsError(f"Output path already exists: {out_path}")

    vectors, _ = embed_text("minilm", words)
    raw = np.asarray(vectors, dtype=np.float32).reshape(NUM_PAIRS, 2, 2, RAW_DIM)
    raw = alias_inputs._validate_array(raw, (NUM_PAIRS, 2, 2, RAW_DIM), "raw")

    with out_path.open("xb") as f:
        np.save(f, raw, allow_pickle=False)
    return raw


def _pair_cosines_and_labels(
    projected: np.ndarray,
    reverse: bool = False,
) -> Tuple[jax.Array, jax.Array]:
    """Compute the 64 synonym-vs-canonical cosines (32 positive, 32 negative)."""
    proj = jnp.asarray(projected, dtype=jnp.float32)
    canon0 = proj[:, 0, 0, :]
    syn0 = proj[:, 0, 1, :]
    canon1 = proj[:, 1, 0, :]
    syn1 = proj[:, 1, 1, :]

    def _batch_cos(a: jax.Array, b: jax.Array) -> jax.Array:
        num = jnp.sum(a * b, axis=-1)
        denom = jnp.maximum(
            jnp.linalg.norm(a, axis=-1) * jnp.linalg.norm(b, axis=-1),
            jnp.float32(EPS),
        )
        return num / denom

    pos = jnp.concatenate([_batch_cos(syn0, canon0), _batch_cos(syn1, canon1)], axis=0)
    neg = jnp.concatenate([_batch_cos(syn0, canon1), _batch_cos(syn1, canon0)], axis=0)
    cosines = jnp.concatenate([pos, neg], axis=0)

    labels = jnp.concatenate(
        [
            jnp.ones((NUM_PAIRS * 2,), dtype=jnp.float32),
            jnp.zeros((NUM_PAIRS * 2,), dtype=jnp.float32),
        ],
        axis=0,
    )
    if reverse:
        labels = jnp.float32(1.0) - labels
    return cosines, labels


def fit(raw: np.ndarray, reverse: bool = False) -> jax.Array:
    """Fit FP32 ``[2]`` (slope, bias) via full-batch Adam (lr=0.05, 500 steps) from zeros."""
    import optax

    alias_inputs = _get_alias_inputs()
    projected = alias_inputs.project(raw)
    cosines, labels = _pair_cosines_and_labels(projected, reverse=reverse)

    optimizer = optax.adam(FIT_LR)
    params = jnp.zeros((2,), dtype=jnp.float32)
    opt_state = optimizer.init(params)

    def loss_fn(p: jax.Array) -> jax.Array:
        logits = p[0] * cosines + p[1]
        return jnp.mean(optax.sigmoid_binary_cross_entropy(logits=logits, labels=labels))

    @jax.jit
    def step(
        p: jax.Array,
        state: optax.OptState,
    ) -> Tuple[jax.Array, optax.OptState]:
        grads = jax.grad(loss_fn)(p)
        updates, new_state = optimizer.update(grads, state, p)
        return optax.apply_updates(p, updates), new_state

    for _ in range(FIT_STEPS):
        params, opt_state = step(params, opt_state)

    return jnp.asarray(params, dtype=jnp.float32)


def adapt(obs: jax.Array, params: jax.Array | None, arm: str) -> jax.Array:
    """Pure JAX FP32 adapter on width-78 observation.

    Interpolates ``obs[:32]`` (current) toward ``obs[32:64]`` (goal) by a
    scalar weight determined by ``arm``; leaves ``obs[32:]`` unchanged.
    """
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")

    obs_f32 = jnp.asarray(obs, dtype=jnp.float32)
    if obs_f32.shape != (OBS_DIM,):
        raise ValueError(f"Expected obs shape ({OBS_DIM},), got {obs_f32.shape}")

    if arm == "raw":
        return obs_f32

    current = obs_f32[:PROJ_DIM]
    goal = obs_f32[PROJ_DIM : 2 * PROJ_DIM]
    cos = _safe_cosine(current, goal)

    if arm == "hard":
        weight = jnp.where(
            cos >= jnp.float32(HARD_THRESHOLD),
            jnp.float32(1.0),
            jnp.float32(0.0),
        )
    else:
        if params is None:
            raise ValueError(f"params is required for arm={arm!r}")
        p = jnp.asarray(params, dtype=jnp.float32)
        if p.shape != (2,):
            raise ValueError(f"Expected params shape (2,), got {p.shape}")
        weight = jax.nn.sigmoid(p[0] * cos + p[1])

    new_current = current + weight * (goal - current)
    return obs_f32.at[:PROJ_DIM].set(new_current)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit J447 two-scalar synonym connector.")
    parser.add_argument("--train", required=True, help="Path to raw J438 inputs .npy file.")
    parser.add_argument("--out", required=True, help="Output .npz path (must not exist).")
    args = parser.parse_args(argv)

    train_path = Path(args.train)
    out_path = Path(args.out)
    if out_path.exists():
        raise FileExistsError(f"Output path already exists: {out_path}")

    raw_bytes = train_path.read_bytes()
    train_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    raw = np.load(train_path, allow_pickle=False)

    learned = np.asarray(fit(raw, reverse=False), dtype=np.float32)
    reversed_params = np.asarray(fit(raw, reverse=True), dtype=np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("xb") as f:
        np.savez(
            f,
            learned=learned,
            reversed=reversed_params,
            train_sha256=np.array(train_sha256),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
