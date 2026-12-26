# J254. Authored conjunction rule on frozen J249 recurrence

**Overall gate:** PASS

Development replay on J249 seed 284 only (held-out layout `original` and `merged`, 512 graphs each, all 12 goals each, `h = 4`). Uses one unchanged `tr.train_seed(284)` router (256 parameters) and a deterministic, no-argument authored message head (`2 -> 16 tanh -> 1 sigmoid`, 65 slots, 7 nonzero) with no head fitting.

> **Disclosure:** Supplied recurrence (`av.forward_features`), exact horizon `h`, max pooling, and threshold `0.5`. The authored head has 65 parameter slots with only 7 nonzero values. This tests representational feasibility on a reused development seed only: **no learning claim, no autonomous planning claim, and no fresh-seed evaluation.**

## Authored Rule Results

| Variant | Reach | Unreach | F0 | F1 | ExactSet | ReachValid | FalseAbst | Wrong | UnreachAcc | F0 Acc | F1 Acc | Untrained | h=1 | Pass |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| original | 4865 | 1279 | 1558 | 1536 | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | 100.00% | 100.00% | 20.82% | 20.75% | True |
| merged | 3843 | 2301 | 933 | 910 | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | 100.00% | 100.00% | 37.45% | 37.94% | True |

## Hard Conjunction Reference & Disagreements

| Variant | Hard ExactSet | Hard ReachValid | Hard UnreachAcc | Set Disagree | Choice Disagree | Max absolute q difference | Auth Ties | Hard Ties |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| original | 100.00% | 100.00% | 0.00% | 0 | 0 | 0.000985 | 0 | 0 |
| merged | 100.00% | 100.00% | 0.00% | 0 | 0 | 0.000985 | 0 | 0 |

**Saved J249 input match:** True
**Split check:** True
**Frozen router:** True
**Frozen authored head:** True

## Replication and limits

Both the [original](authored-rule.json) and [repeat](authored-rule-repeat.json)
reused seed 284. Each recovered the exact set of valid first actions on all
12,288 queries, including 3,580 with neither action feasible. The hard rule
tied on both graph types and is the simpler reference. The 12 goals on each
graph share transitions. The test establishes that this recurrence can carry
a supplied decision rule. It leaves learning and fresh-world transfer open.
