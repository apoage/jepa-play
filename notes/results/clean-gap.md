# J196-clean-gap

Verdict: **PERSISTS** (persists=True)
Seed: 216 | Reference matched: True | Oracle perfect: True

## Replay verification against J195

- Final planner fingerprint: `383498c6966327b53bf90e43d2f470e7953b0aba692286ce138ef88d40ec0faa` (match=True)
- Chosen embedding fingerprint: `06200062089b205be3d6dd692dd33494d7dd6909d63034898faf2de5c500e7d2` (match=True)
- Split passed: True
- Exact true distances: True
- Exact hidden plans: True
- Exact candidate order: True
- Exact primary choices: True

## 2x2 start/goal representation matrix

| Arm | Success | Rate | Ties | Primary Agree | Shared Misses | Repaired | Newly Broken |
|---|---:|---:|---:|---:|---:|---:|---:|
| `word_word` | 449/512 | 87.70% | 0 | 512/512 | 63 | 0 | 0 |
| `clean_word` | 448/512 | 87.50% | 0 | 501/512 | 59 | 4 | 5 |
| `word_clean` | 449/512 | 87.70% | 0 | 503/512 | 60 | 3 | 3 |
| `clean_clean` | 447/512 | 87.30% | 0 | 501/512 | 59 | 4 | 6 |
| `oracle` | 512/512 | 100.00% | 0 | 423/512 | 0 | 63 | 0 |

## Persistence gate breakdown

- Primary (`word_word`) misses: 63
- `clean_clean` success: 447/512 (< 461: True)
- `clean_clean` shared misses: 59/63 (93.7%, >= 51: True)
- Primary misses repaired **only** by joint change (`clean_clean` only): 0
- Indices repaired only by joint change: []

## Losses

- Final train MSE: 0.00021388
- Mean last 50 train MSE: 0.00022088
- Binding MSE (-1 / +1): 0.01218601 / 1.42e-06

## Disclosures
- Retrospective diagnosis of J195 seed 216 only; no fresh generalization or causal training claim.
- Clean arms are privileged diagnostics.
- Reference file is used only after prediction for replay verification.

## Replication and scope

The [independent repeat](clean-gap-repeat.json) produced a byte-identical
score file on the same 512 queries. With both inputs clean, the planner
repaired four misses and introduced six. The word interface alone cannot
explain the deficit on this seed. This comparison leaves open why the
planner ranked the wrong endpoints ahead of successful ones.
