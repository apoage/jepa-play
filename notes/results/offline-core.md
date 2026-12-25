# Offline core across disconnected and connected modes (J24)

Same fitted J23 anonymous navigator (`seed=23`, `width=16`, `ridge=1e-4`,
`threshold=0.1`, `depth<=2`) and local associative recall (`width=256`,
`ridge=1e-4`, `threshold=0.75`) evaluated with external memory off and on.
Teacher is off in all modes. Original action IDs stay inside the environment adapter.

- **Device:** NVIDIA GeForce RTX 3090
- **Perm (scrambled IDs):** `[2, 3, 1, 0]`
- **Overall pass:** `True`

## Large tables required when connected

- **Disconnected modes:** none (only local `Familiar` weights/decoder vocab + J23 `Navigator`).
- **Connected modes (unknown names only):**
  - `name-context/names.npz` contextual vectors + training state centroids (J23 state estimation).
  - Static Glimmer token vectors via `multitoken.data` (J22 `CheckedMemory` adjective verification).
  - Atlas fact table (`notes/results/atlas-facts.json`, clean or +1 rotated).

## Summary

| Mode | Correct | Abstain | Silent wrong | 2-hop | Adj abstain | Unaff correct | Local reads | External reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| local_familiar | 240/240 | 0/240 | 0/240 | 80/80 | 0/160 | 80/80 | 320 | 0 |
| local_familiar_depth1 | 160/240 | 80/240 | 0/240 | 0/80 | 80/160 | 80/80 | 160 | 0 |
| local_fresh | 0/330 | 330/330 | 0/330 | 0/110 | 220/220 | 0/110 | 0 | 0 |
| connected_clean_familiar | 240/240 | 0/240 | 0/240 | 80/80 | 0/160 | 80/80 | 320 | 0 |
| connected_clean_fresh | 283/330 | 47/330 | 0/330 | 89/110 | 44/220 | 107/110 | 0 | 420 |
| connected_rotated_checked_fresh | 107/330 | 223/330 | 0/330 | 0/110 | 220/220 | 107/110 | 0 | 377 |
| connected_rotated_unguarded_fresh | 107/330 | 14/330 | 209/330 | 0/110 | 11/220 | 107/110 | 0 | 428 |

## Gates

- `local_familiar_correct_ge_230`: `True`
- `local_familiar_two_hop_ge_75`: `True`
- `local_familiar_zero_silent_wrong`: `True`
- `connected_familiar_matches_local`: `True`
- `connected_familiar_zero_external_reads`: `True`
- `depth1_local_zero_two_hop`: `True`
- `local_fresh_all_330_abstain`: `True`
- `connected_clean_fresh_ge_255`: `True`
- `connected_clean_fresh_zero_silent_wrong`: `True`
- `connected_rotated_checked_zero_silent_wrong`: `True`
- `connected_rotated_checked_adj_all_220_abstain`: `True`
- `connected_rotated_checked_unaff_ge_90`: `True`
- `connected_rotated_unguarded_ge_180_silent_wrong`: `True`
- `no_off_plan_reads`: `True`
- `passed`: `True`

Local execution counts exclude 11040 extra local lookups across all modes. Each in-vocabulary input and goal example probes four operations afresh. No per-name state cache is used.

## Limits

- Connected verification checks country/adjective edges only; no checking of capital edges is claimed.
- Familiar triples were seen as one-hop facts during training (never trained on 2-hop).
- Abstentions from `CheckedMemory` are conservative rejections (not mutual top-1), not proofs of falsehood.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.offline_core --data-root .data
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_offline_core.py
```
