# J197-fit-sensitivity

Verdict: **SENSITIVE** (sensitive=True)
Seed: 216 | Reference matched: True | Oracle perfect: True

## Replay verification against J196

- `baseline_final_fingerprint_match`: True
- `baseline_clean_choices_exact`: True
- `true_sq_dists_exact`: True
- `hidden_plans_exact`: True
- `candidate_order_exact`: True
- `split_passed`: True
- `init_fingerprint_pattern_valid`: True
- `four_distinct_final_fingerprints`: True

## 2x2 (init_key, batch_key) grid results

| Cell | init_key | batch_key | Success | Rate | Ties | Base Agree | Repaired | New Errors | Delta | Final MSE | Mean Last 50 MSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 216005 | 216004 | 447/512 | 87.30% | 0 | 512/512 | 0 | 0 | +0 | 0.00021388 | 0.00022088 |
| `init_only` | 216105 | 216004 | 503/512 | 98.24% | 0 | 427/512 | 58 | 2 | +56 | 7.22e-05 | 9.663e-05 |
| `batch_only` | 216005 | 216104 | 510/512 | 99.61% | 0 | 421/512 | 65 | 2 | +63 | 7.459e-05 | 6.124e-05 |
| `both` | 216105 | 216104 | 510/512 | 99.61% | 0 | 426/512 | 64 | 1 | +63 | 6.967e-05 | 7.62e-05 |
| `oracle` | - | - | 512/512 | 100.00% | 0 | 420/512 | 65 | 0 | +65 | - | - |

## Sensitivity gate breakdown

- Gate: matched AND oracle perfect AND (>= +26 over 447/512 AND >= 461/512) on at least one single-key change.
- `init_only` (216105, 216004): delta=+56, passes=True
- `batch_only` (216005, 216104): delta=+63, passes=True
- `both` (216105, 216104, descriptive only): delta=+63

## Paired single-factor differences (counts)

- `init_at_base_batch` (`init_only - baseline`): +56
- `init_at_alt_batch` (`both - batch_only`): +0
- `batch_at_base_init` (`batch_only - baseline`): +63
- `batch_at_alt_init` (`both - init_only`): +7
- `difference_in_differences` (`(both - batch_only) - (init_only - baseline)`): -56

## Fingerprints

| Cell | Init Fingerprint | Final Fingerprint |
|---|---|---|
| `baseline` | `bec364cd4dcf5c8a85a4ce0f5cc09d1c2b5cbc83ffd25f371efbc177067084da` | `383498c6966327b53bf90e43d2f470e7953b0aba692286ce138ef88d40ec0faa` |
| `init_only` | `ed8b567e6dee3981e45024955611f677058d0575444071c3cc06697fe1ace6ea` | `f106e50516c67f43fac876c7648f3314d9300c91f06a42b9ecce2c125064b022` |
| `batch_only` | `bec364cd4dcf5c8a85a4ce0f5cc09d1c2b5cbc83ffd25f371efbc177067084da` | `7dbded4a30de926890d2a4f976759b5937a9a8212bf90db4e644a1b5741ec40c` |
| `both` | `ed8b567e6dee3981e45024955611f677058d0575444071c3cc06697fe1ace6ea` | `9c0c48c614388f9958d1436d6bc9d0166b8052c94f0e30108aef1d0294cbd936` |

## Disclosures
- Retrospective matched training diagnostic of J195/J196 seed 216 only.
- No checkpoint selection, fresh generalization claim, or claim that one factor dominates across worlds.
- J196 reference file is loaded only after prediction for replay verification.

## Replication and interpretation

The [independent repeat](fit-sensitivity-repeat.json) produced a byte-identical
score file for the same 512 queries. Both single changes cleared the gate.
Changing initialization added 56 successes at the original batch key and
zero at the alternate batch key. Changing the batch key changed the sequences
sampled with replacement, including their frequencies and order. The grid
does not isolate order alone. The gains overlap, and both alternate batch
runs were within two successes of the ceiling. This one selected world
cannot establish how often such a weak fit occurs.
