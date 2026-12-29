"""Cost-aware reader gate for checking an actuator after an actual move (#182).

Only the scalar sensor mean square residual ``x`` enters the decision score.
Two learned scalar FP32 parameters (``w``, ``b``) parameterize ``w * x + b``.
"""

import jax
import jax.numpy as jnp
import optax

READ_COST = 0.1
BATCH_SIZE = 64
LEARNING_RATE = 0.03


def init():
    """Return initial scalar FP32 parameters ``{'w': 0.0, 'b': 0.0}``."""
    return {
        "w": jnp.array(0.0, dtype=jnp.float32),
        "b": jnp.array(0.0, dtype=jnp.float32),
    }


def logits(p, x):
    """Compute linear decision logits from scalar residual ``x``."""
    return p["w"] * x + p["b"]


def loss(p, x, distortion):
    """Expected cost: ignore pays ``stop_gradient(distortion)``, refresh pays 0.1."""
    prob_read = jax.nn.sigmoid(logits(p, x))
    stopped_distortion = jax.lax.stop_gradient(distortion)
    return jnp.mean((1.0 - prob_read) * stopped_distortion + prob_read * READ_COST)


def fit(x, distortion, seed, steps=1500, *, objective=loss):
    """Fit ``w, b`` with ``jax.lax.scan`` and Adam(0.03) over batches of 64."""
    x = jnp.asarray(x, dtype=jnp.float32)
    distortion = jnp.asarray(distortion, dtype=jnp.float32)
    n = x.shape[0]

    params = init()
    optimizer = optax.adam(LEARNING_RATE)
    opt_state = optimizer.init(params)
    keys = jax.random.split(jax.random.PRNGKey(seed), steps)

    def step(carry, key):
        params, opt_state = carry
        idx = jax.random.randint(key, (BATCH_SIZE,), 0, n)
        xb = x[idx]
        db = distortion[idx]
        loss_val, grads = jax.value_and_grad(objective)(params, xb, db)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return (params, opt_state), loss_val

    (params, _), losses = jax.lax.scan(step, (params, opt_state), keys)
    return params, losses
