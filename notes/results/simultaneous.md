# J50: Simultaneous Opposing Signals (Separate Incoming Readouts vs Aggregate)

## Summary

- Primary gate (both seeds AND all 4 length pairs): **PASS**
- Control gate (J49 aggregate, both seeds AND all 4 length pairs): **FAIL**
- Improvement claim (primary passes all cells AND >=20 more conflicts vs control on each equal-length cell): **FAIL**
- Arm: `infonce`, reused J08 seeds=`[3, 4]`, length pairs=`[[3, 3], [4, 4], [3, 4], [3, 5]]`, rng offset=`17000`, step cap=`9`, max nodes=`8`
- Disclosures: reused seeds (3, 4), fixed two-route topology, explicit per-sender vote accumulation (not learned conflict logic), no general reasoning claim.

## Training, Leakage & Edge Accuracy

| Seed | Params | Stable ok | Full-len in train | Unk | Trunc | Unique clauses | Balance | Edge acc | Edge ties | Elapsed (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 563 | 6/6 | 0 | 0 | 0 | 758 | True | 5220/5220 (1.000) | 0 | 17.957 |
| 4 | 563 | 6/6 | 0 | 0 | 0 | 760 | True | 5220/5220 (1.000) | 0 | 3.761 |

## Per-Seed & Per-Length-Pair Gates (180 queries each)

| Seed | Lengths | Primary Dir/120 | Conf/40 | Unk/20 | Wrong | Gate | Control Dir/120 | Conf/40 | Unk/20 | Wrong | Gate | Gain/Loss (net) | Conf gain | Same-step opposed (P/C) | Sym Both/180 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | (3,3) | 120/120 | 40/40 | 20/20 | 0 | PASS | 100/120 | 40/40 | 20/20 | 0 | FAIL | +20/-0 (+20) | +0 | 40/0 | 180/180 |
| 3 | (4,4) | 120/120 | 40/40 | 20/20 | 0 | PASS | 120/120 | 0/40 | 20/20 | 40 | FAIL | +40/-0 (+40) | +40 | 40/0 | 180/180 |
| 3 | (3,4) | 120/120 | 40/40 | 20/20 | 0 | PASS | 120/120 | 40/40 | 20/20 | 0 | PASS | +0/-0 (+0) | +0 | 0/0 | 180/180 |
| 3 | (3,5) | 120/120 | 40/40 | 20/20 | 0 | PASS | 120/120 | 40/40 | 20/20 | 0 | PASS | +0/-0 (+0) | +0 | 0/0 | 180/180 |
| 4 | (3,3) | 120/120 | 40/40 | 20/20 | 0 | PASS | 120/120 | 0/40 | 20/20 | 40 | FAIL | +40/-0 (+40) | +40 | 40/0 | 180/180 |
| 4 | (4,4) | 120/120 | 40/40 | 20/20 | 0 | PASS | 120/120 | 0/40 | 20/20 | 40 | FAIL | +40/-0 (+40) | +40 | 40/0 | 180/180 |
| 4 | (3,4) | 120/120 | 40/40 | 20/20 | 0 | PASS | 120/120 | 40/40 | 20/20 | 0 | PASS | +0/-0 (+0) | +0 | 0/0 | 180/180 |
| 4 | (3,5) | 120/120 | 40/40 | 20/20 | 0 | PASS | 120/120 | 40/40 | 20/20 | 0 | PASS | +0/-0 (+0) | +0 | 0/0 | 180/180 |

## Per-Status Counts (Primary / Control, 20 each per length pair)

| Seed | Lengths | Status | Truth | Primary L/R/U/C | Control L/R/U/C |
| --- | --- | --- | --- | --- | --- |
| 3 | (3,3) | FF | left | 20/0/0/0 | 20/0/0/0 |
| 3 | (3,3) | FR | conflict | 0/0/0/20 | 0/0/0/20 |
| 3 | (3,3) | FM | left | 20/0/0/0 | 20/0/0/0 |
| 3 | (3,3) | RF | conflict | 0/0/0/20 | 0/0/0/20 |
| 3 | (3,3) | RR | right | 0/20/0/0 | 0/0/0/20 |
| 3 | (3,3) | RM | right | 0/20/0/0 | 0/20/0/0 |
| 3 | (3,3) | MF | left | 20/0/0/0 | 20/0/0/0 |
| 3 | (3,3) | MR | right | 0/20/0/0 | 0/20/0/0 |
| 3 | (3,3) | MM | unknown | 0/0/20/0 | 0/0/20/0 |
| 3 | (4,4) | FF | left | 20/0/0/0 | 20/0/0/0 |
| 3 | (4,4) | FR | conflict | 0/0/0/20 | 20/0/0/0 |
| 3 | (4,4) | FM | left | 20/0/0/0 | 20/0/0/0 |
| 3 | (4,4) | RF | conflict | 0/0/0/20 | 20/0/0/0 |
| 3 | (4,4) | RR | right | 0/20/0/0 | 0/20/0/0 |
| 3 | (4,4) | RM | right | 0/20/0/0 | 0/20/0/0 |
| 3 | (4,4) | MF | left | 20/0/0/0 | 20/0/0/0 |
| 3 | (4,4) | MR | right | 0/20/0/0 | 0/20/0/0 |
| 3 | (4,4) | MM | unknown | 0/0/20/0 | 0/0/20/0 |
| 3 | (3,4) | FF | left | 20/0/0/0 | 20/0/0/0 |
| 3 | (3,4) | FR | conflict | 0/0/0/20 | 0/0/0/20 |
| 3 | (3,4) | FM | left | 20/0/0/0 | 20/0/0/0 |
| 3 | (3,4) | RF | conflict | 0/0/0/20 | 0/0/0/20 |
| 3 | (3,4) | RR | right | 0/20/0/0 | 0/20/0/0 |
| 3 | (3,4) | RM | right | 0/20/0/0 | 0/20/0/0 |
| 3 | (3,4) | MF | left | 20/0/0/0 | 20/0/0/0 |
| 3 | (3,4) | MR | right | 0/20/0/0 | 0/20/0/0 |
| 3 | (3,4) | MM | unknown | 0/0/20/0 | 0/0/20/0 |
| 3 | (3,5) | FF | left | 20/0/0/0 | 20/0/0/0 |
| 3 | (3,5) | FR | conflict | 0/0/0/20 | 0/0/0/20 |
| 3 | (3,5) | FM | left | 20/0/0/0 | 20/0/0/0 |
| 3 | (3,5) | RF | conflict | 0/0/0/20 | 0/0/0/20 |
| 3 | (3,5) | RR | right | 0/20/0/0 | 0/20/0/0 |
| 3 | (3,5) | RM | right | 0/20/0/0 | 0/20/0/0 |
| 3 | (3,5) | MF | left | 20/0/0/0 | 20/0/0/0 |
| 3 | (3,5) | MR | right | 0/20/0/0 | 0/20/0/0 |
| 3 | (3,5) | MM | unknown | 0/0/20/0 | 0/0/20/0 |
| 4 | (3,3) | FF | left | 20/0/0/0 | 20/0/0/0 |
| 4 | (3,3) | FR | conflict | 0/0/0/20 | 20/0/0/0 |
| 4 | (3,3) | FM | left | 20/0/0/0 | 20/0/0/0 |
| 4 | (3,3) | RF | conflict | 0/0/0/20 | 20/0/0/0 |
| 4 | (3,3) | RR | right | 0/20/0/0 | 0/20/0/0 |
| 4 | (3,3) | RM | right | 0/20/0/0 | 0/20/0/0 |
| 4 | (3,3) | MF | left | 20/0/0/0 | 20/0/0/0 |
| 4 | (3,3) | MR | right | 0/20/0/0 | 0/20/0/0 |
| 4 | (3,3) | MM | unknown | 0/0/20/0 | 0/0/20/0 |
| 4 | (4,4) | FF | left | 20/0/0/0 | 20/0/0/0 |
| 4 | (4,4) | FR | conflict | 0/0/0/20 | 20/0/0/0 |
| 4 | (4,4) | FM | left | 20/0/0/0 | 20/0/0/0 |
| 4 | (4,4) | RF | conflict | 0/0/0/20 | 20/0/0/0 |
| 4 | (4,4) | RR | right | 0/20/0/0 | 0/20/0/0 |
| 4 | (4,4) | RM | right | 0/20/0/0 | 0/20/0/0 |
| 4 | (4,4) | MF | left | 20/0/0/0 | 20/0/0/0 |
| 4 | (4,4) | MR | right | 0/20/0/0 | 0/20/0/0 |
| 4 | (4,4) | MM | unknown | 0/0/20/0 | 0/0/20/0 |
| 4 | (3,4) | FF | left | 20/0/0/0 | 20/0/0/0 |
| 4 | (3,4) | FR | conflict | 0/0/0/20 | 0/0/0/20 |
| 4 | (3,4) | FM | left | 20/0/0/0 | 20/0/0/0 |
| 4 | (3,4) | RF | conflict | 0/0/0/20 | 0/0/0/20 |
| 4 | (3,4) | RR | right | 0/20/0/0 | 0/20/0/0 |
| 4 | (3,4) | RM | right | 0/20/0/0 | 0/20/0/0 |
| 4 | (3,4) | MF | left | 20/0/0/0 | 20/0/0/0 |
| 4 | (3,4) | MR | right | 0/20/0/0 | 0/20/0/0 |
| 4 | (3,4) | MM | unknown | 0/0/20/0 | 0/0/20/0 |
| 4 | (3,5) | FF | left | 20/0/0/0 | 20/0/0/0 |
| 4 | (3,5) | FR | conflict | 0/0/0/20 | 0/0/0/20 |
| 4 | (3,5) | FM | left | 20/0/0/0 | 20/0/0/0 |
| 4 | (3,5) | RF | conflict | 0/0/0/20 | 0/0/0/20 |
| 4 | (3,5) | RR | right | 0/20/0/0 | 0/20/0/0 |
| 4 | (3,5) | RM | right | 0/20/0/0 | 0/20/0/0 |
| 4 | (3,5) | MF | left | 20/0/0/0 | 20/0/0/0 |
| 4 | (3,5) | MR | right | 0/20/0/0 | 0/20/0/0 |
| 4 | (3,5) | MM | unknown | 0/0/20/0 | 0/0/20/0 |

## What changed

For seed 3 with two three-step routes, both methods flagged all 40 conflicts. The aggregate method also flagged all 20 agreeing rightward cases as conflicts. Separate readouts corrected those false alarms, but the conflict gain was zero in this cell, below the required 20.

## Costs & Reproduce

Both arms share nine state updates per question. The separate readout projects eight padded sender slots per update (72 per question), versus one endpoint per update (9 per question). Timing covers the whole experiment.

- Total elapsed seconds: `21.74`

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.simultaneous --data-root .data --checkpoint-root .checkpoints
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_simultaneous.py tests/test_two_routes.py
```
