# J210-question-budget

Each group contains four situations. Primary prioritizes groups where a trusted bit would increase the number with a predicted path to the goal. Cheap ranks by disagreement among nearest plans about the first move. Residual ranks by the worst of the four nearest distances. Uniform spends the same budget at random.

Offline asks no questions. Ask uses a question in every group. Oracle uses the true gains to allocate the same 64 questions. Rates count expected viable first moves out of 512 situations per seed. The two inputs repeat the same cases.

Frozen retrospective CPU diagnostic allocating a scarce question budget (64 of 128
quartets) with shared frozen J208 decisions (`q`, `m`, and `offline_m`).
Expected viable counts are computed analytically under uniform random selection
within the cutoff tie block.

Overall useful allocation pass: **PASS**

Stronger claim beyond cheap (>= +1pp each seed & input): **FAIL**

Gates per seed and input (budget = 64):
- `primary >= uniform + 5pp`
- `primary >= offline + 10pp`
- `oracle - primary <= 2pp`
- Exact budget (`sum(w) == 64`) and J208 replay verified

## reply-check.json (`PASS`, beyond_cheap=`False`)

- SHA-256: `c4369dae9473e65ba9d89bfae7d06c9a6ab2818799dc5f26232656f2a0bcf430`
- J204 replay verified: `True`
- J208 replay verified: `True`

| Seed | Primary | Cheap | Residual | Uniform | Offline | Ask | Oracle | Prim-Unif | Prim-Off | Orac-Prim | Prim-Cheap | Gate |
|------|---------|-------|----------|---------|---------|-----|--------|-----------|----------|-----------|------------|------|
| 229 | 90.62% | 89.34% | 79.10% | 80.37% | 69.92% | 90.82% | 90.82% | +10.25pp | +20.70pp | 0.20pp | +1.28pp | PASS |
| 230 | 90.82% | 88.51% | 81.05% | 80.37% | 69.92% | 90.82% | 90.82% | +10.45pp | +20.90pp | 0.00pp | +2.31pp | PASS |
| 231 | 88.69% | 87.99% | 80.27% | 79.88% | 70.90% | 88.87% | 88.87% | +8.81pp | +17.80pp | 0.17pp | +0.70pp | PASS |

Tie blocks at cutoff (budget = 64):

| Seed | Arm | Cutoff | Above | Tie | Below | Tie Prob |
|------|-----|--------|-------|-----|-------|----------|
| 229 | primary | 1 | 47 | 17 | 64 | 1.0000 |
| 229 | cheap | 1 | 55 | 57 | 16 | 0.1579 |
| 229 | residual | 0.00489658 | 63 | 1 | 64 | 1.0000 |
| 229 | oracle | 1 | 43 | 21 | 64 | 1.0000 |
| 230 | primary | 1 | 40 | 24 | 64 | 1.0000 |
| 230 | cheap | 1 | 50 | 66 | 12 | 0.2121 |
| 230 | residual | 0.00472269 | 63 | 1 | 64 | 1.0000 |
| 230 | oracle | 0 | 63 | 65 | 0 | 0.0154 |
| 231 | primary | 0 | 56 | 72 | 0 | 0.1111 |
| 231 | cheap | 1 | 47 | 67 | 14 | 0.2537 |
| 231 | residual | 0.00484359 | 63 | 1 | 64 | 1.0000 |
| 231 | oracle | 0 | 53 | 75 | 0 | 0.1467 |

## reply-check-repeat.json (`PASS`, beyond_cheap=`False`)

- SHA-256: `c4369dae9473e65ba9d89bfae7d06c9a6ab2818799dc5f26232656f2a0bcf430`
- J204 replay verified: `True`
- J208 replay verified: `True`

| Seed | Primary | Cheap | Residual | Uniform | Offline | Ask | Oracle | Prim-Unif | Prim-Off | Orac-Prim | Prim-Cheap | Gate |
|------|---------|-------|----------|---------|---------|-----|--------|-----------|----------|-----------|------------|------|
| 229 | 90.62% | 89.34% | 79.10% | 80.37% | 69.92% | 90.82% | 90.82% | +10.25pp | +20.70pp | 0.20pp | +1.28pp | PASS |
| 230 | 90.82% | 88.51% | 81.05% | 80.37% | 69.92% | 90.82% | 90.82% | +10.45pp | +20.90pp | 0.00pp | +2.31pp | PASS |
| 231 | 88.69% | 87.99% | 80.27% | 79.88% | 70.90% | 88.87% | 88.87% | +8.81pp | +17.80pp | 0.17pp | +0.70pp | PASS |

Tie blocks at cutoff (budget = 64):

| Seed | Arm | Cutoff | Above | Tie | Below | Tie Prob |
|------|-----|--------|-------|-----|-------|----------|
| 229 | primary | 1 | 47 | 17 | 64 | 1.0000 |
| 229 | cheap | 1 | 55 | 57 | 16 | 0.1579 |
| 229 | residual | 0.00489658 | 63 | 1 | 64 | 1.0000 |
| 229 | oracle | 1 | 43 | 21 | 64 | 1.0000 |
| 230 | primary | 1 | 40 | 24 | 64 | 1.0000 |
| 230 | cheap | 1 | 50 | 66 | 12 | 0.2121 |
| 230 | residual | 0.00472269 | 63 | 1 | 64 | 1.0000 |
| 230 | oracle | 0 | 63 | 65 | 0 | 0.0154 |
| 231 | primary | 0 | 56 | 72 | 0 | 0.1111 |
| 231 | cheap | 1 | 47 | 67 | 14 | 0.2537 |
| 231 | residual | 0.00484359 | 63 | 1 | 64 | 1.0000 |
| 231 | oracle | 0 | 53 | 75 | 0 | 0.1467 |

## Scope & Limitations

- Frozen retrospective CPU diagnostic on synthetic J204/J208 outputs; no online deployment.
- No full-plan execution, learned query generation, or policy changes.
- Continuation oracle (first action viable iff min true squared distance <= 0.01).
- Allocation oracle sees actual gain of the same frozen decisions only for scoring.
