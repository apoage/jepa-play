# J92 Bundle Modes (Offline vs Connected J31 Retrieval)

Reconnected the J31 compact evidence sidecar to a saved J91 navigator bundle without refitting.

## Alignment
- Inferred role states `(country, capital, adjective)`: `[1, 2, 0]`
- Inferred `orig -> opaque` perm: `[2, 3, 1, 0]` (matches evidence: `True`)
- Transition Euclidean tolerance: `0.1`

## Results (single J91 load, identical queries, depth=2)
| Mode | Local correct | Local ext calls | Ext correct | Ext abstain | Ext wrong | Two-hop | Ext calls | Bad intermediate | Visuals OK |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| offline | 240/240 | 0 | 0/330 | 330 | 0 | 0/110 | 0 | 0 | True |
| connected | 240/240 | 0 | 245/330 | 85 | 0 | 74/110 | 409 | 0 | True |

## Gates
- `inferred_perm_matches`: `True`
- `local_240_both_zero_ext`: `True`
- `offline_330_abstain_zero_ext`: `True`
- `connected_ext_ge_245`: `True`
- `connected_two_hop_ge_74`: `True`
- `zero_wrong_or_bad_intermediate`: `True`
- `unique_ordered_visuals_both`: `True`
- `passed`: `True`

Checked 320 offline and 651 connected facts across all emitted steps, including partial answers.

## Try the saved core

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.bundle_modes --load .data/j91/navigator.npz --demo Paris German --output-dir .data/j92/offline_tiles
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.bundle_modes --load .data/j91/navigator.npz --demo Reykjavik German --output-dir .data/j92/connected_tiles --evidence .data/checked-evidence.json
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.bundle_modes --data-root .data
```

## Disclosure
Trusted J31 evidence sidecar supplies accepted pair roles and state_ids for the checked closed vocabulary; no unseen generalization claim.
