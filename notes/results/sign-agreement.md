# Exact sign agreement check on all familiar swaps (J90)

J25 system fitted once (`nav_seed=23`, `visual_seed=25`, `depth=2`),
teacher off, external store off.
Same J89 intact auxiliary hub->leaf ridge maps (`64 -> 16`, `ridge=0.0001`, `extra_param_bytes=8192`).
Compares J89 cosine >= 0.75 vs exact sign agreement (all 16 products finite and strictly positive; zero/nonfinite rejects), with no tuning and no additional parameters.

- **Device:** NVIDIA GeForce RTX 3090
- **All gates passed:** `True`

## Exhaustive swap probes (780 unordered pairs x 2 roles = 1560 conditions)

| Arm | Affected accepts | Affected rejects | Affected total | Unaffected accepts | Unaffected rejects | Unaffected total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cosine_j89 | 8 | 6232 | 6240 | 6240 | 0 | 6240 |
| sign_j90 | 0 | 6240 | 6240 | 6240 | 0 | 6240 |

## Control false accepts

Count: `8` directed accepts.

- pair=[4, 34] role=2 action=1 dir=h2l query=Vietnam true=Vietnamese returned=Portuguese
- pair=[4, 34] role=2 action=0 dir=l2h query=Portuguese true=Portugal returned=Vietnam
- pair=[10, 24] role=2 action=1 dir=h2l query=Australia true=Australian returned=Hungarian
- pair=[10, 24] role=2 action=0 dir=l2h query=Hungarian true=Hungary returned=Australia
- pair=[14, 37] role=1 action=2 dir=h2l query=Colombia true=Bogotá returned=Helsinki
- pair=[14, 37] role=1 action=3 dir=l2h query=Helsinki true=Finland returned=Colombia
- pair=[17, 22] role=1 action=2 dir=h2l query=Egypt true=Cairo returned=Moscow
- pair=[17, 22] role=1 action=3 dir=l2h query=Moscow true=Russia returned=Egypt

## Live check (clean 240 + implicated swaps)

Implicated swaps (pair_i, pair_j, swapped_role): `[[4, 34, 2], [10, 24, 2], [14, 37, 1], [17, 22, 1]]`

| Arm | Category | Correct | Abstain | Wrong | Total | Incorrect facts | Visuals match |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| cosine_j89 | clean | 240 | 0 | 0 | 240 | 0 | True |
| cosine_j89 | affected | 0 | 16 | 16 | 32 | 16 | True |
| cosine_j89 | unaffected | 16 | 0 | 0 | 16 | 0 | True |
| sign_j90 | clean | 240 | 0 | 0 | 240 | 0 | True |
| sign_j90 | affected | 0 | 32 | 0 | 32 | 0 | True |
| sign_j90 | unaffected | 16 | 0 | 0 | 16 | 0 | True |

## Gates

- `control_reproduces_j89_four_wrong`: `True`
- `primary_all_6240_affected_rejected`: `True`
- `primary_all_6240_unaffected_accepted`: `True`
- `primary_live_clean_240_exact`: `True`
- `primary_live_unaffected_exact`: `True`
- `primary_live_affected_abstain`: `True`
- `primary_zero_wrong_finals`: `True`
- `primary_zero_incorrect_emitted_facts`: `True`
- `visual_coverage_complete_both_arms`: `True`
- `passed`: `True`

## Assumptions and limitations

- **Targeted known failures:** The four live swap cases were specifically selected because they produced J89 cosine false accepts; they are not an independent held-out test set.
- **Memorization of the same facts:** Both auxiliary ridge maps are fit on the same 40 familiar hub->leaf triples before corruption and do not claim generalization to unseen entities.
- **Intact auxiliary maps:** Both 8192-byte maps and the learned topology are assumed intact at inference.
- **Possible sign collisions:** Exact sign agreement over 16 hashed dimensions has at most `2^16` orthants; in a larger pool or with different hash seeds, two distinct leaves can share the same sign pattern and collide.
- **Limited finite-pool scope:** Results apply only to the fixed 40-triple finite pool with coherent 4-slot bidirectional swaps under seeds 23/25.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.sign_agreement
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_sign_agreement.py tests/test_hub_leaf_check.py
```
