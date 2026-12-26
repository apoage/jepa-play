# J209-question-ties

Does planning improve the question itself after matching branch decision and
tie-breaking rules? Frozen CPU retrospective diagnostic using J208
`action-question.json` and J204 `reply-check.json` / `reply-check-repeat.json`.

Overall question-advantage pass: **FAIL**

Read each column as question rule / action rule after the reply / action tie rule. S counts every first move with a predicted continuation within 0.10 of the goal. V votes for the nearest plan’s first move. D breaks ties by lower summed best squared distance, then minus. M always breaks ties toward minus. Oracle picks the best action for each answer using true outcomes after the question is fixed.

With the same S/D action rule, switching from V to S questions added 6, 9 and 3 viable first moves. The oracle comparison gave the same gains. The third world missed the required gain of six. Across the 384 groups the rules chose different questions 21 times. Each group consists of four equally likely situations.

J208 report SHA-256: `54b129edd53dfec67139d51a21c00d159ce1036d2c712643d6850069bc0d8ba8`

Gate: PASS only if EACH seed EACH input `Q_S` exceeds `Q_V` by >= 1pp (>= 6 of 512)
under BOTH common `S/D` branch rule AND `oracle` branch rule.

## reply-check.json (`FAIL`)

- SHA-256: `c4369dae9473e65ba9d89bfae7d06c9a6ab2818799dc5f26232656f2a0bcf430`
- J208 S/S/D and V/V/M reproduced exactly: `True`

| Seed | S/S/D | S/S/M | S/V/D | S/V/M | V/S/D | V/S/M | V/V/D | V/V/M | Oracle(Q_S) | Oracle(Q_V) | Q disagr. | Gate |
|------|-------|-------|-------|-------|-------|-------|-------|-------|-------------|-------------|-----------|------|
| 229 | 465 | 464 | 465 | 461 | 459 | 458 | 459 | 458 | 465 | 459 | 7 | PASS |
| 230 | 465 | 464 | 465 | 457 | 456 | 455 | 456 | 453 | 465 | 456 | 10 | PASS |
| 231 | 455 | 453 | 455 | 449 | 452 | 450 | 452 | 448 | 455 | 452 | 4 | FAIL |

Paired `Q_S - Q_V` wins / losses / ties count 128 groups. The signed change counts viable first moves out of 512 situations.

| Seed | S/D | S/M | V/D | V/M | Oracle |
|------|-----|-----|-----|-----|--------|
| 229 | 6/0/122 (+6) | 6/0/122 (+6) | 6/0/122 (+6) | 3/0/125 (+3) | 6/0/122 (+6) |
| 230 | 9/0/119 (+9) | 9/0/119 (+9) | 9/0/119 (+9) | 6/1/121 (+4) | 9/0/119 (+9) |
| 231 | 3/0/125 (+3) | 3/0/125 (+3) | 3/0/125 (+3) | 1/0/127 (+1) | 3/0/125 (+3) |

## reply-check-repeat.json (`FAIL`)

- SHA-256: `c4369dae9473e65ba9d89bfae7d06c9a6ab2818799dc5f26232656f2a0bcf430`
- J208 S/S/D and V/V/M reproduced exactly: `True`

| Seed | S/S/D | S/S/M | S/V/D | S/V/M | V/S/D | V/S/M | V/V/D | V/V/M | Oracle(Q_S) | Oracle(Q_V) | Q disagr. | Gate |
|------|-------|-------|-------|-------|-------|-------|-------|-------|-------------|-------------|-----------|------|
| 229 | 465 | 464 | 465 | 461 | 459 | 458 | 459 | 458 | 465 | 459 | 7 | PASS |
| 230 | 465 | 464 | 465 | 457 | 456 | 455 | 456 | 453 | 465 | 456 | 10 | PASS |
| 231 | 455 | 453 | 455 | 449 | 452 | 450 | 452 | 448 | 455 | 452 | 4 | FAIL |

Paired `Q_S - Q_V` wins / losses / ties count 128 groups. The signed change counts viable first moves out of 512 situations.

| Seed | S/D | S/M | V/D | V/M | Oracle |
|------|-----|-----|-----|-----|--------|
| 229 | 6/0/122 (+6) | 6/0/122 (+6) | 6/0/122 (+6) | 3/0/125 (+3) | 6/0/122 (+6) |
| 230 | 9/0/119 (+9) | 9/0/119 (+9) | 9/0/119 (+9) | 6/1/121 (+4) | 9/0/119 (+9) |
| 231 | 3/0/125 (+3) | 3/0/125 (+3) | 3/0/125 (+3) | 1/0/127 (+1) | 3/0/125 (+3) |

## Scope & Limitations

- Frozen synthetic diagnostic on supplied 2:2 partitions with no tuning or fresh worlds.
- `reply-check-repeat.json` is byte-identical to `reply-check.json` and adds no independent observations.
- A first action counts if any continuation can reach the original goal within 0.10. Full-plan execution and learned queries remain untested.
