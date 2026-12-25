# Can an offline probe reject a single false capital link?

Rung 4 follow-up (diagnostic only). Tests whether the exact J20 direction `D`
and a training-only midpoint cutoff reject a single same-country rival city
without seeing the competing claim, in both forward (`country -> capital`, action `0`) and
reverse (`city -> country`, action `1`) directions.

Seed: `26`, nav seed: `14`,
nav depth: `2`, nav threshold: `0.1`,
deterministic, no tuning, no paired test ranking. Device: `NVIDIA GeForce RTX 3090`.
Prompt export SHA256: `3e66730716bf9fa239201d12103f5a08c0593af8d710d8b98828c30f0369c9b2`.
Train/eval full entity names disjoint (160 vs 211).
Shared canonical subwords: **7**.

No teacher runs during evaluation. Pair-specific Glimmer prompt vectors were
already incurred offline per candidate in J20 (`.data/relation-cue/pairs.npz`).
Directions repeat the same 46 decisions; do not treat 92 as independent samples.

The nine unsupported links are true facts without exported prompt vectors.
For them, correct means following the refusal policy. Accepting one violates
the policy even when the factual answer is right.

## Thresholds (training pairs only, strictly `>` accepts)

| Arm | Cue | Mean pos | Mean neg | Cutoff |
| --- | --- | ---: | ---: | ---: |
| primary | capital | 0.289065 | -0.181736 | 0.053664 |
| association | association | 0.138484 | 0.036254 | 0.087369 |

## Results (46 supported, 9 unsupported scored separately)

| Arm | Store | Dir | Pop | Accepted / Total | Correct | Wrong accept | False refusal | Coverage |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| primary | clean | forward | supported | 46/46 | 46 | 0 | 0 | 1.000 |
| primary | clean | forward | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| primary | clean | reverse | supported | 46/46 | 46 | 0 | 0 | 1.000 |
| primary | clean | reverse | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| primary | corrupted | forward | supported | 1/46 | 45 | 1 | 0 | 0.022 |
| primary | corrupted | forward | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| primary | corrupted | reverse | supported | 1/46 | 45 | 1 | 0 | 0.022 |
| primary | corrupted | reverse | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| association | clean | forward | supported | 17/46 | 17 | 0 | 29 | 0.370 |
| association | clean | forward | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| association | clean | reverse | supported | 17/46 | 17 | 0 | 29 | 0.370 |
| association | clean | reverse | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| association | corrupted | forward | supported | 2/46 | 44 | 2 | 0 | 0.043 |
| association | corrupted | forward | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| association | corrupted | reverse | supported | 2/46 | 44 | 2 | 0 | 0.043 |
| association | corrupted | reverse | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| plain | clean | forward | supported | 46/46 | 46 | 0 | 0 | 1.000 |
| plain | clean | forward | unsupported | 9/9 | 0 | 9 | 0 | 1.000 |
| plain | clean | reverse | supported | 46/46 | 46 | 0 | 0 | 1.000 |
| plain | clean | reverse | unsupported | 9/9 | 0 | 9 | 0 | 1.000 |
| plain | corrupted | forward | supported | 46/46 | 0 | 46 | 0 | 1.000 |
| plain | corrupted | forward | unsupported | 9/9 | 0 | 9 | 0 | 1.000 |
| plain | corrupted | reverse | supported | 46/46 | 0 | 46 | 0 | 1.000 |
| plain | corrupted | reverse | unsupported | 9/9 | 0 | 9 | 0 | 1.000 |
| abstain | clean | forward | supported | 0/46 | 0 | 0 | 46 | 0.000 |
| abstain | clean | forward | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| abstain | clean | reverse | supported | 0/46 | 0 | 0 | 46 | 0.000 |
| abstain | clean | reverse | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| abstain | corrupted | forward | supported | 0/46 | 46 | 0 | 0 | 0.000 |
| abstain | corrupted | forward | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |
| abstain | corrupted | reverse | supported | 0/46 | 46 | 0 | 0 | 0.000 |
| abstain | corrupted | reverse | unsupported | 0/9 | 9 | 0 | 0 | 0.000 |

## Verdict: **FAILED**

- `primary_clean_forward_ge_39`: True
- `primary_clean_reverse_ge_39`: True
- `primary_corrupt_forward_0_rivals`: False
- `primary_corrupt_reverse_0_rivals`: False
- `primary_clean_forward_0_unsupported`: True
- `primary_clean_reverse_0_unsupported`: True
- `primary_corrupt_forward_0_unsupported`: True
- `primary_corrupt_reverse_0_unsupported`: True
- `plain_corrupt_forward_46_rivals`: True
- `plain_corrupt_reverse_46_rivals`: True

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.single_claim --data-root .data
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_single_claim.py
```
