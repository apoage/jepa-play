# J208-action-question

Each question splits four possible situations into two pairs. The rule commits to
one first move per answer before receiving a trusted bit. It chooses the split
covering the most situations with a predicted plan within 0.10 of the goal.
When moves tie it prefers the smaller sum of best squared distances, then minus.
Tied questions go to the first split.

Fixed uses the first split. Uniform averages all three splits. Offline gets no bit.
Cheap votes using only each situation’s nearest plan and breaks move ties toward minus.
Oracle chooses using simulator distances. The repeat uses the same queries.

Each seed needs at least 75% viable first moves, gains of at least five percentage
points over fixed and uniform, ten over offline, and a gap of at most five to oracle.

CPU retrospective diagnostic using frozen J204 `honest` predicted squared distances
(including rows the planner would abstain on). Seeds 229..231, 128 quartets of 4 per seed
(`default_rng(seed*1000+40).permutation(512).reshape(128,4)`). Continuation oracle
scoring first action only (viable iff min true squared distance in move <= 0.01).

Overall pass: **PASS**

## reply-check.json (`PASS`)

- SHA-256: `c4369dae9473e65ba9d89bfae7d06c9a6ab2818799dc5f26232656f2a0bcf430`
- J204 replay verified: `True`

| Seed | Primary | Fixed | Uniform | Offline | Cheap | Oracle | Gate |
|------|---------|-------|---------|---------|-------|--------|------|
| 229 | 90.82% | 77.15% | 77.15% | 69.92% | 89.45% | 91.02% | PASS |
| 230 | 90.82% | 79.10% | 77.54% | 69.92% | 88.48% | 91.21% | PASS |
| 231 | 88.87% | 77.34% | 77.28% | 70.90% | 87.50% | 89.26% | PASS |

## reply-check-repeat.json (`PASS`)

- SHA-256: `c4369dae9473e65ba9d89bfae7d06c9a6ab2818799dc5f26232656f2a0bcf430`
- J204 replay verified: `True`

| Seed | Primary | Fixed | Uniform | Offline | Cheap | Oracle | Gate |
|------|---------|-------|---------|---------|-------|--------|------|
| 229 | 90.82% | 77.15% | 77.15% | 69.92% | 89.45% | 91.02% | PASS |
| 230 | 90.82% | 79.10% | 77.54% | 69.92% | 88.48% | 91.21% | PASS |
| 231 | 88.87% | 77.34% | 77.28% | 70.90% | 87.50% | 89.26% | PASS |

## Scope & Limitations

- Only synthetic mixtures and supplied 2:2 questions; no learned query generation.
- Cheap (majority nearest-plan first move) comparison is descriptive only.
- Continuation oracle (not full-plan execution). No deployment claim.
