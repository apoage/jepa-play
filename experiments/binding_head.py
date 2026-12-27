"""Measure frozen MiniLM attention head routing for color-owner binding.

Offline candidate screen (J581) checking whether a single attention head routes a
final color query token (index 11) to the matching owner token (index 1 or 5)
across counterfactual swaps, compared against two controls:
  - embedding: same layer's Q/K projections applied to capture depth 0 inputs
  - permuted: native layer inputs with a fixed random permutation applied to Q
    coordinates only (np.random.default_rng(581).permutation(head_dim))

No causal reuse or reasoning claim is made here.
"""
from __future__ import annotations

import numpy as np

OWNER_POSITIONS = (1, 5)
QUERY_POSITION = 11
PERMUTATION_SEED = 581
PARITY_TOLERANCE = 1e-5


def _logits_for_owners(q, k, owner_idx, query_idx: int, scale: float):
    """Compute scaled pre-softmax logits [num_heads, 2] at query_idx for owner_idx."""
    import jax.numpy as jnp

    q_pos = q[query_idx]  # [num_heads, head_dim]
    k_owners = k[owner_idx]  # [2, num_heads, head_dim]
    return jnp.einsum("hd,ohd->ho", q_pos, k_owners) * scale


def _reconstruct_attention(q, k, v, mask_2d, scale: float):
    """Reconstruct SelfAttention output [seq, dim] from Q, K, V."""
    import jax
    import jax.numpy as jnp

    seq, num_heads, head_dim = q.shape
    dim = num_heads * head_dim
    logits = jnp.einsum("qhd,khd->hqk", q, k) * scale
    logits = jnp.where(mask_2d[None, :, :], logits, jnp.finfo(jnp.float32).min)
    weights = jax.nn.softmax(logits.astype(jnp.float32), axis=-1).astype(q.dtype)
    return jnp.einsum("hqk,khd->qhd", weights, v).reshape(seq, dim)


def measure(model, ids) -> dict:
    """Measure native, embedding-control, and Q-permuted owner logits plus parity.

    Args:
        model: eqx_zoo Encoder-compatible model with `embeddings` and
            `encoder.layer[i].attention.self.{query, key, value, num_heads}`.
        ids: int32 array of shape [num_groups, num_rows, seq_len] (typically [24, 8, 14]),
            with no padding.

    Returns:
        Dict with keys:
          - "native": float32 numpy array [num_groups, num_rows, num_layers, num_heads, 2]
          - "embedding": float32 numpy array [num_groups, num_rows, num_layers, num_heads, 2]
          - "permuted": float32 numpy array [num_groups, num_rows, num_layers, num_heads, 2]
          - "parity": float max absolute error between reconstructed full native attention
            output and layer.attention.self(x, mask) across all examples and layers.
    """
    import jax
    import jax.numpy as jnp

    from experiments.layer_capture import capture

    ids_np = np.asarray(ids, dtype=np.int32)
    if ids_np.ndim != 3:
        raise ValueError(f"expected ids with shape [groups, rows, seq], got {ids_np.shape}")
    num_groups, num_rows, seq = ids_np.shape
    if seq <= max(*OWNER_POSITIONS, QUERY_POSITION):
        raise ValueError(
            f"sequence length {seq} too short for owner positions {OWNER_POSITIONS} "
            f"and query position {QUERY_POSITION}"
        )

    num_examples = num_groups * num_rows
    flat_ids = jnp.asarray(ids_np.reshape(num_examples, seq), dtype=jnp.int32)
    mask_1d = jnp.ones((seq,), dtype=bool)
    mask_2d = jnp.ones((seq, seq), dtype=bool)
    owner_idx = jnp.asarray(OWNER_POSITIONS, dtype=jnp.int32)

    layers = model.encoder.layer
    num_layers = len(layers)
    num_heads = int(layers[0].attention.self.num_heads)
    dim = int(layers[0].attention.self.query.out_features)
    head_dim = dim // num_heads
    if head_dim * num_heads != dim:
        raise ValueError(f"hidden dim {dim} not divisible by num_heads {num_heads}")

    perm = jnp.asarray(np.random.default_rng(PERMUTATION_SEED).permutation(head_dim), dtype=jnp.int32)
    scale = float(head_dim**-0.5)

    with jax.default_matmul_precision("highest"):
        states = jax.vmap(lambda row: capture(model, row, mask_1d))(flat_ids)
        # states: [num_examples, num_layers + 1, seq, dim]
        emb_states = states[:, 0, :, :]

        native_layers = []
        embed_layers = []
        perm_layers = []
        max_parity = 0.0

        for layer_idx, layer in enumerate(layers):
            attn = layer.attention.self
            x_native = states[:, layer_idx, :, :]

            def _proj(x):
                q = jax.vmap(attn.query)(x).reshape(seq, num_heads, head_dim)
                k = jax.vmap(attn.key)(x).reshape(seq, num_heads, head_dim)
                v = jax.vmap(attn.value)(x).reshape(seq, num_heads, head_dim)
                return q, k, v

            def _layer_step(x_nat, x_emb):
                q_n, k_n, v_n = _proj(x_nat)
                q_e, k_e, _ = _proj(x_emb)
                q_p = q_n[:, :, perm]

                nat_logits = _logits_for_owners(q_n, k_n, owner_idx, QUERY_POSITION, scale)
                emb_logits = _logits_for_owners(q_e, k_e, owner_idx, QUERY_POSITION, scale)
                perm_logits = _logits_for_owners(q_p, k_n, owner_idx, QUERY_POSITION, scale)

                recon = _reconstruct_attention(q_n, k_n, v_n, mask_2d, scale)
                ref = attn(x_nat, mask_2d)
                err = jnp.max(jnp.abs(recon - ref))
                return nat_logits, emb_logits, perm_logits, err

            nat_l, emb_l, perm_l, errs = jax.vmap(_layer_step)(x_native, emb_states)
            native_layers.append(np.asarray(nat_l, dtype=np.float32))
            embed_layers.append(np.asarray(emb_l, dtype=np.float32))
            perm_layers.append(np.asarray(perm_l, dtype=np.float32))
            layer_error = float(np.max(np.asarray(errs, dtype=np.float32)))
            if not np.isfinite(layer_error):
                raise ValueError("Nonfinite attention reconstruction error")
            max_parity = max(max_parity, layer_error)

    native_arr = np.stack(native_layers, axis=1).reshape(num_groups, num_rows, num_layers, num_heads, 2)
    embed_arr = np.stack(embed_layers, axis=1).reshape(num_groups, num_rows, num_layers, num_heads, 2)
    perm_arr = np.stack(perm_layers, axis=1).reshape(num_groups, num_rows, num_layers, num_heads, 2)

    return {
        "native": native_arr.astype(np.float32, copy=False),
        "embedding": embed_arr.astype(np.float32, copy=False),
        "permuted": perm_arr.astype(np.float32, copy=False),
        "parity": float(max_parity),
    }
