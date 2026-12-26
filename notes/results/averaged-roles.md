# J199-averaged-roles

Primary gate: **PASS** | Improvement evidence: **PASS**
Seeds: [217, 218, 219] | Distinct planners: term=True, avg=True
Pooled: terminal **1464/1536** (95.31%) -> averaged **1535/1536** (99.93%) (delta=+71, headroom=72, positive_seeds=3/3)

## Per-seed paired terminal vs averaged (window 1800..1999, N=200)

| Seed | Truth | Chosen | Terminal | Averaged | Delta | Agree | Repaired | Broken | Ties (T/A) | Final MSE | Mean Last 50 | Mean Win 200 | Pass |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 217 | -1 | -1 | 466/512 (91.02%) | 512/512 (100.00%) | +46 | 448/512 | 46 | 0 | 0/0 | 0.00011951 | 0.00015807 | 0.00015313 | PASS |
| 218 | +1 | +1 | 493/512 (96.29%) | 512/512 (100.00%) | +19 | 469/512 | 19 | 0 | 0/0 | 5.879e-05 | 7.046e-05 | 7.126e-05 | PASS |
| 219 | -1 | -1 | 505/512 (98.63%) | 511/512 (99.80%) | +6 | 491/512 | 7 | 1 | 0/0 | 5.426e-05 | 6.589e-05 | 8.463e-05 | PASS |

## Averaged planner arms and margins

| Seed | Keys | Primary | Reord Agree | Redraw Agree | Opp Ctrl (Margin) | Bag Ctrl (Margin) | Swp Goal (Margin) | Oracle |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 217 | 512/512 | 100.0% | 512/512 | 512/512 | 9.2% (+90.8pp) | 7.8% (+92.2pp) | 10.5% (+89.5pp) | 100.0% |
| 218 | 512/512 | 100.0% | 512/512 | 512/512 | 9.8% (+90.2pp) | 7.6% (+92.4pp) | 9.2% (+90.8pp) | 100.0% |
| 219 | 512/512 | 99.8% | 512/512 | 512/512 | 9.8% (+90.0pp) | 11.1% (+88.7pp) | 9.4% (+90.4pp) | 100.0% |

## Fingerprints

| Seed | Init Fingerprint | Terminal Fingerprint | Averaged Fingerprint |
|---:|---|---|---|
| 217 | `354013b74277ad4680c7bc4b7dbcfd73e4f7ff4323555d774a348645a9a748b7` | `0c2de1fe20c26284fa3fddc422c8e3448bce485a31574502c329eb0cfe942d4c` | `42366e58567bc3d5800771e7df287c14b6022f73feeb551050ccc5e3f4707232` |
| 218 | `6b499b362aa0bfb7ec8f8b23255d506f431bd1af5f51da16576728433bb9cd5f` | `2e064dee396c2af1a7bd7ab09353cc50178d75274b2b329738963cc690f5d4f4` | `b961691d64cc4e8ce1c51e3b0b9d634f3c08ec7f0c9a53a1d0a303bf3ebd893c` |
| 219 | `5ae2f0d7515799c37ccf00c015d3fda3f0d4951c7d81e16c82f914f8c699f9a7` | `faa324d11f505a6f158c98a129fe031b3f011dee71687db4fea3a14f1240a386` | `bc017ae01ad453cf8f4397e30c7f6b68c9f9b3060b72550395435824ff831a6c` |

## Disclosures
- Circular rotations of the withheld linear order `('dax', 'zup', 'wug')` appear in training.
- Token classes (`dax`, `wug`, known nuisance `zup`, and shared `v000..v255`) are supplied.
- Binding hypothesis class is restricted to two local circular offsets (`-1` vs `+1`).
- Ridge fits use paired clean training states and ignore `zup`.
- Planning uses exhaustive search over all 16 supplied 4-step action strings.
- No autonomous parsing, general syntax, or natural language claim.

## Replication and scope

The [independent repeat](averaged-roles-repeat.json) produced a byte-identical
score file on the same 1,536 decisions. Across the three fresh seeds averaging
repaired all 72 terminal errors and introduced one new miss on seed 219.
The net gain was 71 goals, or 4.62 percentage points. Each world had its own
training run. These results test the training recipe across worlds and leave
transfer of a single frozen planner to unfamiliar dynamics open.
