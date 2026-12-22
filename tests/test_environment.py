"""The stack works and stays PyTorch-free. No project code is tested here yet."""
import importlib.util

import equinox as eqx
import jax
import jax.numpy as jnp
import optax


def test_no_pytorch():
    assert importlib.util.find_spec("torch") is None


def test_one_small_model_learns():
    key_model, key_data = jax.random.split(jax.random.key(0))
    model = eqx.nn.MLP(4, 1, 16, 1, key=key_model)
    x = jax.random.normal(key_data, (64, 4))
    y = x[:, :1] - x[:, 1:2]
    optimiser = optax.adam(1e-2)
    state = optimiser.init(eqx.filter(model, eqx.is_array))

    @eqx.filter_value_and_grad
    def loss_fn(model):
        return jnp.mean((jax.vmap(model)(x) - y) ** 2)

    @eqx.filter_jit
    def step(model, state):
        loss, grads = loss_fn(model)
        updates, state = optimiser.update(grads, state)
        return eqx.apply_updates(model, updates), state, loss

    average_answer = jnp.mean((y - y.mean()) ** 2)
    for _ in range(300):
        model, state, loss = step(model, state)
    assert loss < 0.1 * average_answer
