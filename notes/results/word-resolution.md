# J191: Word Resolution Symbolic Reference Diagnostic

**Overall gate:** PASS

## Scope & Disclosures
- Fixed bin-center symbolic reference on fresh seeds using the J190 generator `[205, 206, 207]` (`512` starts each, `32` per hidden plan).
- Primary resolution: `256` equal-width bins per axis (`x, y` mod `2*pi`). Diagnostic only: `[32, 64, 128]`.
- Axis-specific fixed lexicon bijection; decoded strictly to bin centers. Picker receives only start/goal word strings, lexicon, supplied J183 dynamics, 16 action strings, and random tie order.
- This is neither a mathematical upper bound nor language learning. Misses from fixed bin-center decoding do not prove irreducible ambiguity.

## Per-Seed Results

| Seed | Method | Success | Misses | Hidden Top-1 | Ties | Rev Agree | Distinct Pairs | Conflicting |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 205 | bins_32 | 431/512 (84.18%) | 81 | 405/512 (79.10%) | 0 | 512/512 | 506 | 3 |
| 205 | bins_64 | 499/512 (97.46%) | 13 | 479/512 (93.55%) | 0 | 512/512 | 512 | 0 |
| 205 | bins_128 | 512/512 (100.00%) | 0 | 508/512 (99.22%) | 0 | 512/512 | 512 | 0 |
| 205 | bins_256 | 512/512 (100.00%) | 0 | 511/512 (99.80%) | 0 | 512/512 | 512 | 0 |
| 205 | rolled_256 | 33/512 (6.45%) | 479 | 32/512 (6.25%) | 0 | - | 512 | 0 |
| 205 | oracle | 512/512 (100.00%) | 0 | 512/512 (100.00%) | 0 | - | - | - |
| 206 | bins_32 | 418/512 (81.64%) | 94 | 396/512 (77.34%) | 0 | 512/512 | 508 | 2 |
| 206 | bins_64 | 493/512 (96.29%) | 19 | 476/512 (92.97%) | 0 | 512/512 | 512 | 0 |
| 206 | bins_128 | 512/512 (100.00%) | 0 | 509/512 (99.41%) | 0 | 512/512 | 512 | 0 |
| 206 | bins_256 | 512/512 (100.00%) | 0 | 510/512 (99.61%) | 0 | 512/512 | 512 | 0 |
| 206 | rolled_256 | 31/512 (6.05%) | 481 | 30/512 (5.86%) | 0 | - | 512 | 0 |
| 206 | oracle | 512/512 (100.00%) | 0 | 512/512 (100.00%) | 0 | - | - | - |
| 207 | bins_32 | 417/512 (81.45%) | 95 | 392/512 (76.56%) | 0 | 512/512 | 510 | 0 |
| 207 | bins_64 | 496/512 (96.88%) | 16 | 481/512 (93.95%) | 0 | 512/512 | 510 | 0 |
| 207 | bins_128 | 512/512 (100.00%) | 0 | 508/512 (99.22%) | 0 | 512/512 | 512 | 0 |
| 207 | bins_256 | 512/512 (100.00%) | 0 | 511/512 (99.80%) | 0 | 512/512 | 512 | 0 |
| 207 | rolled_256 | 28/512 (5.47%) | 484 | 26/512 (5.08%) | 0 | - | 512 | 0 |
| 207 | oracle | 512/512 (100.00%) | 0 | 512/512 (100.00%) | 0 | - | - | - |

## Pooled Results (3 seeds, 1536 queries)

| Method | Success | Misses | Hidden Top-1 | Ties |
|:---|---:|---:|---:|---:|
| bins_32 | 1266/1536 (82.42%) | 270 | 1193/1536 (77.67%) | 0 |
| bins_64 | 1488/1536 (96.88%) | 48 | 1436/1536 (93.49%) | 0 |
| bins_128 | 1536/1536 (100.00%) | 0 | 1525/1536 (99.28%) | 0 |
| bins_256 | 1536/1536 (100.00%) | 0 | 1532/1536 (99.74%) | 0 |
| rolled_256 | 92/1536 (5.99%) | 1444 | 88/1536 (5.73%) | 0 |
| oracle | 1536/1536 (100.00%) | 0 | 1536/1536 (100.00%) | 0 |

## Gate Summary
- Seed 205: PASS (balanced=True, oracle=True, rev_identical=True, primary>=95%=True, primary>=rolled+30pp=True)
- Seed 206: PASS (balanced=True, oracle=True, rev_identical=True, primary>=95%=True, primary>=rolled+30pp=True)
- Seed 207: PASS (balanced=True, oracle=True, rev_identical=True, primary>=95%=True, primary>=rolled+30pp=True)
