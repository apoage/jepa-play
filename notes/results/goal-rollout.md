# J244. Goal-conditioned planning via frozen two-relation rollout

**Overall gate:** PASS

Across the two runs, 524 accepted plans changed. All were valid alternate solutions. Acceptance masks and success counts agreed. The maximum absolute change in endpoint similarity was below 0.0000003. A separate RTX 3090 check reproduced all three initial fingerprints with JAX 0.12.2. CPU initialization differed by less than 4 × 10⁻⁹ in one or two entries per seed.

In the [first run](goal-rollout.json) and [repeat](goal-rollout-repeat.json) on the same seeds, exhaustive search selected a valid plan for every one of 14,747 reachable goals and abstained on all 3,685 unreachable goals per run. Greedy choice reached 2,842 reachable goals. Removing the action bonus or always choosing 0000 reached 1,536 each. The 12 goals per graph share predictions and are correlated.

The goal must be reached after exactly four actions. The planner ranks the 16 predicted endpoints by cosine similarity to the goal, breaks ties in binary order and abstains below 0.80. Only after selection does the evaluator execute the plan on the true graph. F0 and F1 count goals requiring a specific first action. Both means either first action permits a solution. UnreachAcc is the fraction of unreachable goals incorrectly accepted.

Each seed required at least 100 unreachable goals and 100 forced goals per first action. Required rates were at least 95% accepted correct among reachable goals, at most 1% accepted among unreachable goals and at least 95% correct first actions on each forced subset. Abstentions count as failures on reachable goals. The required advantage over each control was 40 percentage points.

Uses unchanged J243 `train_seed` (256 parameters, frozen before test generation) on held-out layout only (512 graphs/seed, 12 goals/graph, exact 4-step horizon). Handwritten exhaustive search over all 16 binary plans with cosine threshold `0.80`.

> **Disclosure:** Fixed synthetic grammar (24 clauses, 12 nodes, two Hamiltonian cycles), exact 4-step horizon, handwritten exhaustive search, and fixed cosine threshold `0.80`. No claim of learned search, general planning, or autonomous abstention.

## Per-Seed Results

| Seed | Reach | Unreach | F0 | F1 | Both | AccCorr | FalseAbst | Wrong | UnreachAcc | F0 Acc | F1 Acc | Pass |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 272 | 4893 | 1251 | 1528 | 1577 | 1788 | 100.00% | 0.00% | 0.00% | 0.00% | 100.00% | 100.00% | True |
| 273 | 4942 | 1202 | 1577 | 1619 | 1746 | 100.00% | 0.00% | 0.00% | 0.00% | 100.00% | 100.00% | True |
| 274 | 4912 | 1232 | 1560 | 1539 | 1813 | 100.00% | 0.00% | 0.00% | 0.00% | 100.00% | 100.00% | True |

## Controls (Raw Reachable Success vs Exhaustive Accepted-Correct)

| Seed | Exhaustive (acc) | Greedy (raw) | Δ Greedy | Zero-bonus (raw) | Δ Zero-bonus | Goal-blind (raw) | Δ Goal-blind |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 272 | 100.00% | 19.72% | +80.28pp | 10.46% | +89.54pp | 10.46% | +89.54pp |
| 273 | 100.00% | 18.68% | +81.32pp | 10.36% | +89.64pp | 10.36% | +89.64pp |
| 274 | 100.00% | 19.42% | +80.58pp | 10.42% | +89.58pp | 10.42% | +89.58pp |
