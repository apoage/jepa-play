# J195-role-binding

Status: **FAIL**
Seeds: [214, 215, 216] | Distinct frozen planners: True

## Per-seed binding & planning

| Seed | Truth | Chosen | MSE(-1) | MSE(+1) | MSE(bag) | Keys | Primary | Reord Agree | Redraw Agree | Opp Ctrl | Bag Ctrl | Swp Goal | Oracle | Pass |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 214 | +1 | +1 | 0.012068 | 0.000001 | 0.017752 | 512/512 | 98.2% | 512/512 | 512/512 | 9.8% | 10.7% | 7.8% | 100.0% | PASS |
| 215 | -1 | -1 | 0.000001 | 0.012096 | 0.017848 | 512/512 | 99.2% | 512/512 | 512/512 | 7.0% | 7.6% | 8.6% | 100.0% | PASS |
| 216 | +1 | +1 | 0.012186 | 0.000001 | 0.017642 | 512/512 | 87.7% | 512/512 | 512/512 | 8.6% | 9.0% | 8.2% | 100.0% | FAIL |

## Disclosures
- Token classes (`dax`, `wug`, nuisance `zup`, and shared `v000..v255`) are supplied.
- Binding hypothesis class is restricted to two local circular offsets (`-1` vs `+1`).
- Ridge fits use paired clean training states and ignore `zup`.
- Planning uses exhaustive search over all 16 supplied 4-step action strings.
- No autonomous parsing or general syntax claim.

## Replication and interpretation

The [independent GPU replication](role-binding-repeat.json) reproduced the
score file byte for byte. Both runs failed the same predeclared gate. Each
seed needed at least 461 successes. Across the 1,536 distinct queries there
were 1,460 successes. The pooled rate cannot override seed 216.

| Seed | Selected / 512 | Opposite wins / losses | Bag wins / losses | Swapped goal wins / losses |
|---|---:|---:|---:|---:|
| 214 | 503 | 454 / 1 | 449 / 1 | 463 / 0 |
| 215 | 508 | 472 / 0 | 469 / 0 | 464 / 0 |
| 216 | 449 | 411 / 6 | 407 / 4 | 408 / 1 |

Wins and losses are from the selected rule’s perspective against each
control. All methods had zero ties. All 1,536 choices survived both clause
reordering and filler replacement. The withheld order is a **linear**
ordering of clauses. Its rotations occur in training, and the circular
encoder sees familiar local relationships. The selected rule sums the
two marker-value embeddings and ignores the nuisance clause by design.

The 16,832-parameter planner and 32,768 selected embedding parameters were
fit separately. The two candidate fits used 5,120 training frames each.
Seed 216 had a higher mean planner training loss over the final 50 updates
(0.000221 versus 0.000074 and 0.000063). The experiment lacks a clean-input
arm on the same planner, so the source of the misses remains unresolved.
