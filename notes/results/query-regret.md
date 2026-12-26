# J218-query-regret

The first choice in each group accounted for 212 of the 215 extra questions in [J217](query-scorer.md). Across all decisions, changing how ties were broken among questions with identical scorer inputs could save at most four locally. The other 211 required choosing a different pair of plan-count patterns. Both runs yielded the same breakdown on the same situations.

At each visited decision we compare the chosen split with the best available split assuming optimal play thereafter. These differences add up to the extra questions in each tree. The test requires positive excess in each world, at least 75% attributable to selecting a different pattern from the optimal ones, and at most 25% remaining when entropy selects the split at these same decisions.

- Overall ranking-dominance gate (all seeds, both reports): **PASS**
- Valid traces / telescoping / signature score invariance: **True / True / True**

## Report: `query-scorer.json` (primary)

| Seed | DP | Scorer | Entropy | Excess | Tie (i) | Rank (ii) | Rank % | Ent local | Ent/Exc % | Gate |
|-----:|---:|-------:|--------:|-------:|--------:|----------:|-------:|----------:|----------:|:----:|
| 232 | 1341 | 1420 | 1344 | 79 | 2 | 77 | 97.5% | 5 | 6.3% | PASS |
| 233 | 1357 | 1426 | 1361 | 69 | 0 | 69 | 100.0% | 2 | 2.9% | PASS |
| 234 | 1331 | 1398 | 1333 | 67 | 2 | 65 | 97.0% | 2 | 3.0% | PASS |

### Root vs deeper (scorer nodes)

| Seed | Split | Nodes | Excess nodes | Total delta | Tie (i) | Rank (ii) | Ent local |
|-----:|-------|------:|-------------:|------------:|--------:|----------:|----------:|
| 232 | root | 64 | 51 | 77 | 2 | 75 | 3 |
| 232 | deeper | 283 | 1 | 2 | 0 | 2 | 2 |
| 233 | root | 64 | 45 | 69 | 0 | 69 | 2 |
| 233 | deeper | 291 | 0 | 0 | 0 | 0 | 0 |
| 234 | root | 64 | 45 | 66 | 1 | 65 | 2 |
| 234 | deeper | 278 | 1 | 1 | 1 | 0 | 0 |

## Report: `query-scorer-repeat.json` (repeat)

| Seed | DP | Scorer | Entropy | Excess | Tie (i) | Rank (ii) | Rank % | Ent local | Ent/Exc % | Gate |
|-----:|---:|-------:|--------:|-------:|--------:|----------:|-------:|----------:|----------:|:----:|
| 232 | 1341 | 1420 | 1344 | 79 | 2 | 77 | 97.5% | 5 | 6.3% | PASS |
| 233 | 1357 | 1426 | 1361 | 69 | 0 | 69 | 100.0% | 2 | 2.9% | PASS |
| 234 | 1331 | 1398 | 1333 | 67 | 2 | 65 | 97.0% | 2 | 3.0% | PASS |

### Root vs deeper (scorer nodes)

| Seed | Split | Nodes | Excess nodes | Total delta | Tie (i) | Rank (ii) | Ent local |
|-----:|-------|------:|-------------:|------------:|--------:|----------:|----------:|
| 232 | root | 64 | 51 | 77 | 2 | 75 | 3 |
| 232 | deeper | 283 | 1 | 2 | 0 | 2 | 2 |
| 233 | root | 64 | 45 | 69 | 0 | 69 | 2 |
| 233 | deeper | 291 | 0 | 0 | 0 | 0 | 0 |
| 234 | root | 64 | 45 | 66 | 1 | 65 | 2 |
| 234 | deeper | 278 | 1 | 1 | 1 | 0 | 0 |

## Scope & Limitations

- Retrospective attribution on frozen J217 reports; not a new held-out result.
- Term (ii) does not prove learnability across nodes or representation impossibility.
- Local entropy delta evaluates the entropy choice at scorer-reached nodes only; downstream paths differ.
