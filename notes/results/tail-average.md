# J198-tail-average

Verdict: **PASS** (stabilized=True)
Seed: 216 | Reference matched: True | Oracle: 512/512
Worst cell: **447/512** (terminal) -> **511/512** (averaged)

## Replay verification against J197

- `all_four_final_fingerprints_match`: True
- `all_four_terminal_choices_exact`: True
- `true_sq_dists_exact`: True
- `hidden_plans_exact`: True
- `candidate_order_exact`: True
- `split_passed`: True
- `init_fingerprint_pattern_valid`: True
- `four_distinct_final_fingerprints`: True
- `avg_sample_count_exact`: True

## Paired terminal vs tail-averaged results (window 1800..1999, N=200)

| Cell | init_key | batch_key | Terminal | Averaged | Delta | Ties (T/A) | Agree | Repaired | New Errors | Final MSE | Mean Last 50 | Mean Win 200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 216005 | 216004 | 447/512 (87.30%) | 512/512 (100.00%) | +65 | 0/0 | 424/512 | 65 | 0 | 0.00021388 | 0.00022088 | 0.00012021 |
| `init_only` | 216105 | 216004 | 503/512 (98.24%) | 511/512 (99.80%) | +8 | 0/0 | 486/512 | 9 | 1 | 7.22e-05 | 9.663e-05 | 0.0001025 |
| `batch_only` | 216005 | 216104 | 510/512 (99.61%) | 512/512 (100.00%) | +2 | 0/0 | 499/512 | 2 | 0 | 7.459e-05 | 6.124e-05 | 0.00011714 |
| `both` | 216105 | 216104 | 510/512 (99.61%) | 511/512 (99.80%) | +1 | 0/0 | 494/512 | 2 | 1 | 6.967e-05 | 7.62e-05 | 0.00011722 |

## Stabilization gate breakdown

- Gate: matched AND oracle perfect AND baseline averaged >= 473/512 (+26 over 447) AND each other averaged cell loses <= 5 vs its own terminal.
- `baseline` avg delta vs 447: +65 (passes=True)
- Other cell losses vs own terminal: {'init_only': -8, 'batch_only': -2, 'both': -1} (within_limit=True)

## Fingerprints

| Cell | Init Fingerprint | Terminal Fingerprint | Averaged Fingerprint |
|---|---|---|---|
| `baseline` | `bec364cd4dcf5c8a85a4ce0f5cc09d1c2b5cbc83ffd25f371efbc177067084da` | `383498c6966327b53bf90e43d2f470e7953b0aba692286ce138ef88d40ec0faa` | `40f1ab70c1e342b13c1bda3565f231aa1d5e40286b9fbb86b70998cb62da91e1` |
| `init_only` | `ed8b567e6dee3981e45024955611f677058d0575444071c3cc06697fe1ace6ea` | `f106e50516c67f43fac876c7648f3314d9300c91f06a42b9ecce2c125064b022` | `ca4ff81e4a8b74e9b494def6e3d41d4b7e1ee07c7dbe1d78319f085984f8e8fc` |
| `batch_only` | `bec364cd4dcf5c8a85a4ce0f5cc09d1c2b5cbc83ffd25f371efbc177067084da` | `7dbded4a30de926890d2a4f976759b5937a9a8212bf90db4e644a1b5741ec40c` | `2491872368f90d65cb870b64620f2b9d69dcadc8dc882095ead4126cb4a88c88` |
| `both` | `ed8b567e6dee3981e45024955611f677058d0575444071c3cc06697fe1ace6ea` | `9c0c48c614388f9958d1436d6bc9d0166b8052c94f0e30108aef1d0294cbd936` | `be1d576b70b1edb62d3a8de560b774c7019f16c86a2ebaf25c7636343da19c38` |

## Disclosures
- Retrospective paired intervention on J197 seed 216 only.
- Unweighted float32 arithmetic mean of trainable predictor + action vector leaves over updates 1801..2000 inclusive (indices 1800..1999); no optimizer-state averaging, no feedback into training, no auxiliary fit, no other windows.
- No test-based selection, no fresh generalization claim, and no claim of identification of failure mechanism.
- J197 reference file is loaded only after prediction for replay verification.

## Replication and interpretation

The [independent repeat](tail-average-repeat.json) reproduced the score file
byte for byte. All four terminal planner fingerprints and choices matched
J197. The same 512 queries were reused across fits and runs. Averaging
repaired all 65 original baseline misses. It also introduced one new miss
in each of the two alternate-initialization fits despite their net gains.
Fresh worlds and learned observations remain untested here.
