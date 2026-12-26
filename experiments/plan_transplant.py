"""J330-plan-transplant: Selective side-update transplant into untrained read_action.

Transfers only the authored side-update subcircuit from
``experiments.authored_revision.build_params()`` into a fresh
``experiments.memory_fit.init_memory_params(seed)`` initialization, while
withholding all action weights (``wa``, ``ba``, ``read_w``, ``read_b``) and all
other hidden/state rows.

Overwritten rows for ``transfer`` and ``sham``:
  - ``w1``, ``b1`` rows: ``(66, 67, 69, 71, 72, 77)``
  - ``wz``, ``bz``, ``wh``, ``bh``, ``h0`` rows: ``(1, 2, 3)``
For ``sham``, only ``wz[1, 69]`` is negated (reply trigger sign flip).
Every other entry preserves its original FP32 value from ``init_memory_params``.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import authored_revision, memory_fit
from jepa_play import read_action

EXPERIMENT_ID: str = "J330-plan-transplant"
ARMS: Tuple[str, ...] = ("aligned", "transfer", "sham")

W1_B1_ROWS: Tuple[int, ...] = (66, 67, 69, 71, 72, 77)
STATE_ROWS: Tuple[int, ...] = (1, 2, 3)
SHAM_WZ_INDEX: Tuple[int, int] = (1, 69)

DEV_WORLD_SEED: int = 1402
DEV_INIT_SEED: int = 17


def _fresh_copy(params: Dict[str, jax.Array]) -> Dict[str, jax.Array]:
    return {
        k: jnp.array(np.asarray(v, dtype=np.float32), dtype=jnp.float32, copy=True)
        for k, v in params.items()
    }


def initialize(seed: int, arm: str) -> Dict[str, jax.Array]:
    """Initialize FP32 ``read_action`` params for ``aligned``, ``transfer``, or ``sham``.

    Returns a fresh dict matching ``memory_fit.init_memory_params(seed)`` keys,
    shapes, and FP32 dtypes. No rescaling and no new parameter freeze.
    """
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")

    base = memory_fit.init_memory_params(int(seed))
    out_np = {k: np.array(np.asarray(v, dtype=np.float32), copy=True) for k, v in base.items()}

    if arm in ("transfer", "sham"):
        authored = authored_revision.build_params()
        auth_np = {k: np.asarray(v, dtype=np.float32) for k, v in authored.items()}

        for r in W1_B1_ROWS:
            out_np["w1"][r, :] = auth_np["w1"][r, :]
            out_np["b1"][r] = auth_np["b1"][r]

        for r in STATE_ROWS:
            out_np["wz"][r, :] = auth_np["wz"][r, :]
            out_np["bz"][r] = auth_np["bz"][r]
            out_np["wh"][r, :] = auth_np["wh"][r, :]
            out_np["bh"][r] = auth_np["bh"][r]
            out_np["h0"][r] = auth_np["h0"][r]

        if arm == "sham":
            r, c = SHAM_WZ_INDEX
            out_np["wz"][r, c] = np.float32(-out_np["wz"][r, c])

    params = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in out_np.items()}
    read_action.validate_params(params)
    return params


def assigned_slot_report() -> Dict[str, Any]:
    """Report exact assigned slot count and nonzero counts for the transplant."""
    authored = authored_revision.build_params()
    auth_np = {k: np.asarray(v, dtype=np.float32) for k, v in authored.items()}

    per_tensor: Dict[str, Dict[str, int]] = {}
    total_assigned = 0
    total_nonzero_transfer = 0

    for name, rows in (
        ("w1", W1_B1_ROWS),
        ("b1", W1_B1_ROWS),
        ("wz", STATE_ROWS),
        ("bz", STATE_ROWS),
        ("wh", STATE_ROWS),
        ("bh", STATE_ROWS),
        ("h0", STATE_ROWS),
    ):
        arr = auth_np[name]
        sl = arr[list(rows)]
        n_slots = int(sl.size)
        n_nz = int(np.count_nonzero(sl))
        per_tensor[name] = {"assigned": n_slots, "nonzero": n_nz}
        total_assigned += n_slots
        total_nonzero_transfer += n_nz

    r, c = SHAM_WZ_INDEX
    sham_val = np.float32(-auth_np["wz"][r, c])
    transfer_val = auth_np["wz"][r, c]
    return {
        "total_assigned": total_assigned,
        "total_nonzero_transfer": total_nonzero_transfer,
        "total_nonzero_sham": total_nonzero_transfer,
        "sham_wz_transfer": float(transfer_val),
        "sham_wz_sham": float(sham_val),
        "per_tensor": per_tensor,
    }


if __name__ == "__main__":
    rep = assigned_slot_report()
    print(f"{EXPERIMENT_ID} assigned slots={rep['total_assigned']}, nonzero={rep['total_nonzero_transfer']}")
