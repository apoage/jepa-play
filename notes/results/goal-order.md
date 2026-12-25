# J116 Goal Order (Isolating Suffix-Scored Unfamiliar-Goal Probing)

Loads J91 once (seeds 23/25/31), runs 240 probes over 120 local words, recomputes J100's 83 clean anonymous bidirectional links as an opaque lookup only, and builds the J115 local suffix index from the 120 familiar words. Evaluates the goal-probing stage on all 330 J107 external requests (+1 cyclic atlas, cold per request).

## Startup (Separate from Query Calls)
- `startup_lookups` (local hub bags): `240`
- `startup_local_estimate_calls` (local vocab suffix index): `120`
- Familiar words per inferred state: `{'0': 40, '1': 40, '2': 40}`

## Summary
| Arm | Calls | Max/req | Supported | Abstain | Miss misclass |
|---|---:|---:|---:|---:|---:|
| primary (suffix-ordered) | 690 | 4 | 258 | 72 | 0 |
| diversity_only (scores=0) | 802 | 4 | - | - | - |
| ascending J107 [0, 1, 2, 3] | 876 | - | - | - | - |
| best_fixed (oracle) [0, 1, 3, 2] | 802 | 4 | - | - | 0 |

- Savings vs best fixed order: `112` calls
- J107 parity: `{'compared': True, 'checked': 330, 'exact_parity': True, 'mismatches': 0}`
- Exemplars: `165` unique, `330` repeated-exemplar requests, `0` unique-exemplar requests

## By Inferred State (Primary)
| State | Requests | Calls |
|---|---:|---:|
| unknown | 72 | 288 |
| 0 | 88 | 92 |
| 1 | 92 | 142 |
| 2 | 78 | 168 |

## All 24 Fixed Action Orders
| Order | Calls | Max/req | Parity mismatches | Miss misclass |
|---|---:|---:|---:|---:|
| [0, 1, 3, 2] | 802 | 4 | 0 | 0 |
| [1, 0, 3, 2] | 802 | 4 | 0 | 0 |
| [0, 3, 1, 2] | 812 | 4 | 0 | 0 |
| [1, 3, 0, 2] | 812 | 4 | 0 | 0 |
| [0, 2, 3, 1] | 822 | 4 | 0 | 0 |
| [0, 3, 2, 1] | 822 | 4 | 0 | 0 |
| [3, 0, 1, 2] | 822 | 4 | 0 | 0 |
| [3, 1, 0, 2] | 822 | 4 | 0 | 0 |
| [2, 0, 3, 1] | 832 | 4 | 0 | 0 |
| [3, 0, 2, 1] | 832 | 4 | 0 | 0 |
| [2, 3, 0, 1] | 842 | 4 | 0 | 0 |
| [3, 2, 0, 1] | 842 | 4 | 0 | 0 |
| [0, 1, 2, 3] | 876 | 4 | 0 | 0 |
| [1, 0, 2, 3] | 876 | 4 | 0 | 0 |
| [0, 2, 1, 3] | 886 | 4 | 0 | 0 |
| [1, 3, 2, 0] | 896 | 4 | 0 | 0 |
| [2, 0, 1, 3] | 896 | 4 | 0 | 0 |
| [3, 1, 2, 0] | 906 | 4 | 0 | 0 |
| [2, 3, 1, 0] | 916 | 4 | 0 | 0 |
| [3, 2, 1, 0] | 916 | 4 | 0 | 0 |
| [1, 2, 0, 3] | 960 | 4 | 0 | 0 |
| [1, 2, 3, 0] | 970 | 4 | 0 | 0 |
| [2, 1, 0, 3] | 970 | 4 | 0 | 0 |
| [2, 1, 3, 0] | 980 | 4 | 0 | 0 |

## Gates
- `exact_parity_vs_j107_all_330`: `True`
- `zero_miss_misclassified`: `True`
- `primary_ge_30_fewer_than_best_fixed`: `True`
- `primary_max_calls_le_4`: `True`
- `ascending_reproduces_876`: `True`
- `passed`: `True`

## Disclosure
Fixed 4-action hub-and-leaf topology with prefiltered known J100 anonymous evidence (83 bidirectional links / 166 directed keys) and a local suffix spelling prior (lengths 1, 2, 3) fitted only on the 120 familiar local vocabulary words. Isolates the goal-probing stage on 330 J107 external exemplar requests (no answer execution, no visual claims, no unseen performance or corruption claim).
