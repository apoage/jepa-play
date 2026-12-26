# J212-second-bit

The rule skipped 312 of 1,536 follow-ups and missed eight goals. The cheaper rule stopped when both nearest plan IDs agreed. It skipped 246 and missed none. Always asking twice also solved every case. The repeat uses the same situations.

Each seed required at least 98% success, at least 10% skipped follow-ups, at most one percentage point lost against always asking twice, and at least three points gained over skipping the same number of pairs at random. The stronger test required two additional percentage points of skips over the cheap rule while losing at most one point of success. Neither test requires zero errors.

Retrospective CPU diagnostic testing local stopping after the J211 primary
question when a second trusted yes/no bit is available. First asks the exact
J211 primary question recomputed from honest predicted distances. One trusted
reply leaves a pair of two rows. Using ONLY that pair's two 16-plan predicted
squared distance vectors, the planner stops if the J211 branch plan has
predicted squared distance `<= 0.01` in BOTH rows. Otherwise it asks one more
bit and executes the nearest plan of the revealed row (ties: smallest ID).

Overall useful stopping: **PASS**
Overall stronger claim (vs cheap): **PASS**
J211 report SHA-256: `07f09b65b5c201d85baf0c8575258b4b8115b9f349396c2f75da45a0414d34d8`

## reply-check.json (useful: `PASS`, stronger: `PASS`)

- SHA-256: `c4369dae9473e65ba9d89bfae7d06c9a6ab2818799dc5f26232656f2a0bcf430`
- J204 replay verified: `True`
- J211 replay verified: `True`

| Seed | Primary | Always stop | Always two | Cheap | Uniform (exp) | Skip (prim/cheap) | Q/sit | Wrong stops (p/r) | Extra fail vs 2 | Gain/Loss vs cheap | Useful | Stronger |
|------|---------|-------------|------------|-------|---------------|-------------------|-------|-------------------|-----------------|--------------------|--------|----------|
| 229 | 99.41% (509) | 59.96% (307) | 100.00% (512) | 100.00% (512) | 91.24% (467.16) | 112/88 | 1.781 | 3/3 | 3 | +0/-3 | PASS | PASS |
| 230 | 99.41% (509) | 59.57% (305) | 100.00% (512) | 100.00% (512) | 91.79% (469.95) | 104/78 | 1.797 | 3/3 | 3 | +0/-3 | PASS | PASS |
| 231 | 99.61% (510) | 58.59% (300) | 100.00% (512) | 100.00% (512) | 92.24% (472.25) | 96/80 | 1.812 | 2/2 | 2 | +0/-2 | PASS | PASS |

## reply-check-repeat.json (useful: `PASS`, stronger: `PASS`)

- SHA-256: `c4369dae9473e65ba9d89bfae7d06c9a6ab2818799dc5f26232656f2a0bcf430`
- J204 replay verified: `True`
- J211 replay verified: `True`

| Seed | Primary | Always stop | Always two | Cheap | Uniform (exp) | Skip (prim/cheap) | Q/sit | Wrong stops (p/r) | Extra fail vs 2 | Gain/Loss vs cheap | Useful | Stronger |
|------|---------|-------------|------------|-------|---------------|-------------------|-------|-------------------|-----------------|--------------------|--------|----------|
| 229 | 99.41% (509) | 59.96% (307) | 100.00% (512) | 100.00% (512) | 91.24% (467.16) | 112/88 | 1.781 | 3/3 | 3 | +0/-3 | PASS | PASS |
| 230 | 99.41% (509) | 59.57% (305) | 100.00% (512) | 100.00% (512) | 91.79% (469.95) | 104/78 | 1.797 | 3/3 | 3 | +0/-3 | PASS | PASS |
| 231 | 99.61% (510) | 58.59% (300) | 100.00% (512) | 100.00% (512) | 92.24% (472.25) | 96/80 | 1.812 | 2/2 | 2 | +0/-2 | PASS | PASS |

## Scope & Limitations

- Frozen retrospective diagnostic on J204 `honest` predicted squared distances.
- Trusted yes/no answers, supplied questions, and synthetic quartet mixtures only.
- No learned stopping policy, fresh worlds, or general safety claim.
