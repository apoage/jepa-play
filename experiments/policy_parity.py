"""J497-policy-parity: Bitwise parity check for archived aligned policy vs candidate step.

Compares the archived ``experiments.answer_skip.step(..., variant="aligned")``
against an injected ``candidate(params, observation, state)`` over pre-encoded
FP32 observation episodes ``(T, 78)``. Both steps run inside separate
``jax.jit`` compilations starting from ``params["h0"]`` for each episode.
Fails closed on empty inputs, bad shapes/dtypes, non-finite values, or any
bitwise difference in ``state``, ``logits``, ``margin``, ``segment_latent``,
or ``action``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from experiments import answer_skip
from jepa_play import read_action, recurrent

StepFn = Callable[
    [Mapping[str, jax.Array], jax.Array, jax.Array],
    recurrent.StepOutput,
]


def _validate_fp32_array(
    arr: Any,
    expected_shape: tuple[int, ...],
    label: str,
) -> np.ndarray:
    """Validate shape, FP32 dtype, and finiteness of an output or input array."""
    if not hasattr(arr, "dtype") or not hasattr(arr, "shape"):
        raise TypeError(f"{label} must be an array-like object with dtype and shape")
    if arr.dtype != np.float32 and arr.dtype != jnp.float32:
        raise ValueError(f"{label} dtype {arr.dtype} != float32")
    np_arr = np.asarray(arr, dtype=np.float32)
    if np_arr.shape != expected_shape:
        raise ValueError(f"{label} shape {np_arr.shape} != {expected_shape}")
    if not bool(np.all(np.isfinite(np_arr))):
        raise ValueError(f"{label} contains non-finite values")
    return np_arr


def _validate_action_array(arr: Any, label: str) -> np.ndarray:
    """Validate scalar integer action array."""
    if not hasattr(arr, "dtype") or not hasattr(arr, "shape"):
        raise TypeError(f"{label} must be an array-like object with dtype and shape")
    np_arr = np.asarray(arr)
    if not np.issubdtype(np_arr.dtype, np.integer):
        raise ValueError(f"{label} dtype {np_arr.dtype} is not an integer dtype")
    if np_arr.shape != ():
        raise ValueError(f"{label} shape {np_arr.shape} != ()")
    return np_arr


def _assert_bitwise_fp32_equal(
    ref: np.ndarray,
    cand: np.ndarray,
    label: str,
) -> None:
    """Assert exact IEEE-754 bitwise equality between two FP32 arrays."""
    ref_bits = np.ascontiguousarray(ref, dtype=np.float32).view(np.uint32)
    cand_bits = np.ascontiguousarray(cand, dtype=np.float32).view(np.uint32)
    if not np.array_equal(ref_bits, cand_bits):
        raise ValueError(f"Bitwise FP32 mismatch in {label}")


def _validate_episode(ep: Any, episode_index: int) -> np.ndarray:
    """Validate one episode array: non-empty FP32 (T, 78) with finite values."""
    if not hasattr(ep, "dtype") or not hasattr(ep, "shape"):
        raise TypeError(
            f"Episode {episode_index} must be an array-like object with dtype and shape"
        )
    if ep.dtype != np.float32 and ep.dtype != jnp.float32:
        raise ValueError(
            f"Episode {episode_index} dtype {ep.dtype} != float32"
        )
    np_ep = np.asarray(ep, dtype=np.float32)
    if np_ep.ndim != 2 or np_ep.shape[1] != recurrent.OBS_DIM:
        raise ValueError(
            f"Episode {episode_index} shape {np_ep.shape} != (T, {recurrent.OBS_DIM})"
        )
    if np_ep.shape[0] <= 0:
        raise ValueError(f"Episode {episode_index} must be non-empty (T > 0)")
    if not bool(np.all(np.isfinite(np_ep))):
        raise ValueError(f"Episode {episode_index} contains non-finite values")
    return np_ep


def compare(
    params: Mapping[str, jax.Array],
    episodes: Iterable[np.ndarray | jax.Array],
    *,
    candidate: StepFn,
) -> dict[str, int]:
    """Compare archived ``answer_skip.step(..., variant="aligned")`` vs ``candidate``.

    Parameters
    ----------
    params:
        7-action READ policy parameters validated by ``read_action.validate_params``.
    episodes:
        Non-empty iterable of non-empty FP32 arrays, each shaped ``(T, 78)``.
    candidate:
        Injectable step function ``candidate(params, observation, state)`` returning
        a ``recurrent.StepOutput``.

    Returns
    -------
    dict[str, int]
        JSON-safe dict with ``{"episodes": n_episodes, "steps": n_steps}``.
    """
    if not callable(candidate):
        raise TypeError("candidate must be callable")

    read_action.validate_params(params)

    ref_jit = jax.jit(
        lambda p, obs, st: answer_skip.step(p, obs, st, variant="aligned")
    )
    cand_jit = jax.jit(lambda p, obs, st: candidate(p, obs, st))

    params_jax = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in params.items()}
    h0 = params_jax["h0"]

    n_episodes = 0
    n_steps = 0

    for ep_idx, raw_ep in enumerate(episodes):
        ep = _validate_episode(raw_ep, ep_idx)
        n_episodes += 1

        ref_state = h0
        cand_state = h0

        for step_idx in range(ep.shape[0]):
            obs = jnp.asarray(ep[step_idx], dtype=jnp.float32)
            ref_out = ref_jit(params_jax, obs, ref_state)
            cand_out = cand_jit(params_jax, obs, cand_state)

            if not isinstance(cand_out, recurrent.StepOutput):
                raise TypeError(
                    f"Episode {ep_idx} step {step_idx}: candidate must return StepOutput"
                )

            prefix = f"episode {ep_idx} step {step_idx}"
            ref_state_np = _validate_fp32_array(
                ref_out.state, (recurrent.STATE_DIM,), f"{prefix} ref.state"
            )
            cand_state_np = _validate_fp32_array(
                cand_out.state, (recurrent.STATE_DIM,), f"{prefix} cand.state"
            )
            _assert_bitwise_fp32_equal(ref_state_np, cand_state_np, f"{prefix} state")

            ref_logits_np = _validate_fp32_array(
                ref_out.logits, (read_action.NUM_ACTIONS,), f"{prefix} ref.logits"
            )
            cand_logits_np = _validate_fp32_array(
                cand_out.logits, (read_action.NUM_ACTIONS,), f"{prefix} cand.logits"
            )
            _assert_bitwise_fp32_equal(ref_logits_np, cand_logits_np, f"{prefix} logits")

            ref_margin_np = _validate_fp32_array(
                ref_out.margin, (), f"{prefix} ref.margin"
            )
            cand_margin_np = _validate_fp32_array(
                cand_out.margin, (), f"{prefix} cand.margin"
            )
            _assert_bitwise_fp32_equal(ref_margin_np, cand_margin_np, f"{prefix} margin")

            ref_seg_np = _validate_fp32_array(
                ref_out.segment_latent,
                (recurrent.STATE_DIM,),
                f"{prefix} ref.segment_latent",
            )
            cand_seg_np = _validate_fp32_array(
                cand_out.segment_latent,
                (recurrent.STATE_DIM,),
                f"{prefix} cand.segment_latent",
            )
            _assert_bitwise_fp32_equal(
                ref_seg_np, cand_seg_np, f"{prefix} segment_latent"
            )

            ref_action_np = _validate_action_array(ref_out.action, f"{prefix} ref.action")
            cand_action_np = _validate_action_array(
                cand_out.action, f"{prefix} cand.action"
            )
            if int(ref_action_np) != int(cand_action_np):
                raise ValueError(
                    f"Action mismatch at {prefix}: ref={int(ref_action_np)} != cand={int(cand_action_np)}"
                )

            ref_state = ref_out.state
            cand_state = cand_out.state
            n_steps += 1

    if n_episodes == 0:
        raise ValueError("episodes iterable must be non-empty")

    return {"episodes": n_episodes, "steps": n_steps}
