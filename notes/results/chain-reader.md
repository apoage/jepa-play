# J44: Chain Reader (Frozen J08 InfoNCE Core + Symbolic Reachability)

## Summary

- Overall gate: **PASS**
- Arm: `infonce`, K=`4`, length=`72`, seeds=`[0, 1, 2]`
- Synthetic scaffolding: each clause is formatted with `WORDINGS_3[0]` and independently shuffled + mirrored (p=0.5) using `default_rng(seed + 12000)`. Primary parses `(a, b)` in surface order from each clause via regex and queries the frozen core with `WORDINGS_2[1]` (`what is on the left?`). A symbolic BFS reachability routine composes predicted directed edges.
- Disclosure: fixed wordings (`WORDINGS_3[0]`, `WORDINGS_2[1]`) may or may not be held out for a given seed; atomic facts may have been seen in training. No claim of learned chaining, JEPA superiority, or beating a parser/join.

## Wording & Leakage Checks

| Seed | W2[1] trained | W3[0] trained | Held-out full recipes in train | Unknown tokens (D/P/S) | Truncated (D/P/S) | Leakage pass |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | True | True | 0 | 0/0/0 | 0/0/0 | True |
| 1 | False | True | 0 | 0/0/0 | 0/0/0 | True |
| 2 | False | False | 0 | 0/0/0 | 0/0/0 | True |

## Whole-Chain Accuracy (out of 240)

| Seed | Edges | Primary | Direct | First | Swapped | P-D | P-F | P-S | L/R/CT (Primary) | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 3 | 240/240 (1.000) | 179/240 (0.746) | 78/240 (0.325) | 80/240 (0.333) | +61 | +162 | +160 | 80/80/80 | PASS |
| 0 | 4 | 240/240 (1.000) | 156/240 (0.650) | 79/240 (0.329) | 80/240 (0.333) | +84 | +161 | +160 | 80/80/80 | PASS |
| 1 | 3 | 240/240 (1.000) | 211/240 (0.879) | 74/240 (0.308) | 80/240 (0.333) | +29 | +166 | +160 | 80/80/80 | PASS |
| 1 | 4 | 240/240 (1.000) | 199/240 (0.829) | 86/240 (0.358) | 80/240 (0.333) | +41 | +154 | +160 | 80/80/80 | PASS |
| 2 | 3 | 240/240 (1.000) | 111/240 (0.463) | 82/240 (0.342) | 80/240 (0.333) | +129 | +158 | +160 | 80/80/80 | PASS |
| 2 | 4 | 240/240 (1.000) | 75/240 (0.312) | 83/240 (0.346) | 80/240 (0.333) | +165 | +157 | +160 | 80/80/80 | PASS |

## Edge Orientation Accuracy

| Seed | Edges | Primary | Swapped | First | Primary ties | Swapped ties |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 3 | 720/720 (1.000) | 0/720 (0.000) | 367/720 (0.510) | 0 | 0 |
| 0 | 4 | 960/960 (1.000) | 0/960 (0.000) | 482/960 (0.502) | 0 | 0 |
| 1 | 3 | 720/720 (1.000) | 0/720 (0.000) | 339/720 (0.471) | 0 | 0 |
| 1 | 4 | 960/960 (1.000) | 0/960 (0.000) | 483/960 (0.503) | 0 | 0 |
| 2 | 3 | 720/720 (1.000) | 0/720 (0.000) | 356/720 (0.494) | 0 | 0 |
| 2 | 4 | 960/960 (1.000) | 0/960 (0.000) | 479/960 (0.499) | 0 | 0 |

## Reading cost and interpretation

Across the three checkpoints, direct answering uses 1,440 whole-question inputs. The primary method uses 5,040 single-clause inputs followed by graph search. The swapped control uses another 5,040. The first-mention rule needs no model reads. These counts describe inputs before batching. They do not measure speed.

The reader chooses between two supplied object names. Direct answering chooses among three relation labels. The comparison measures the combined effect of decomposition, candidate restriction and the supplied graph algorithm.

Reproduction requires the local J08 InfoNCE checkpoints in `.checkpoints/tiny_core` and the matching J07 answer-vector files in `.data/solved`.

## Runtime & Reproduce

- Total elapsed seconds: `13.203`
- Reproduce:
```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.chain_reader
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_chain_reader.py
```
