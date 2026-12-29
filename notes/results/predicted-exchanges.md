# Round 180 · Choose moves from their predicted consequences

A planner trained on the predicted effect of **one sampled move per problem** learned to choose exchanges and stop. All three fits solved every five-slot goal with a shortest plan, despite training on four slots. **The gate failed** at larger sizes. Keep the [supervised four-slot head](four-slots.md) as the reference. The prediction-trained head remains a useful example of learning without expert action labels.

| Slots | Predicted gain | Unit-vector gain | Authored score | Supervised reference |
|---|---|---|---|---|
| 3 | 512, 512, 512 | 512, 512, 512 | 512, 512, 512 | 512, 512, 512 |
| 5 | 512, 512, 512 | 512, 512, 512 | 512, 512, 512 | 512, 512, 512 |
| 8 | 512, 512, 509 | 512, 510, 509 | 512, 512, 509 | 512, 512, 512 |
| 16 | 500, 500, 498 | 486, 482, 484 | 500, 499, 498 | 511, 512, 508 |
| 32 | 419, 427, 447 | 360, 372, 385 | 413, 423, 445 | 502, 504, 500 |

Entries are shortest plans ending in STOP out of 512, for seeds 11, 12 and 13. No arm in the table stopped in the wrong order. The primary learner timed out twice on the eight-slot test for seed 13 and 3, 2 and 2 times on the sixteen-slot test. Its shuffled control and the unit variant's shuffled control achieved zero shortest multi-step plans.

## Where the decision comes from

The [frozen JEPA](role-operator.md) encodes the supplied start and target. During training one uniformly sampled swap drives the [discrete predictor](role-stability.md). The change in squared distance to the target, summed over all positions and channels, supervises the difference between the sampled command score and STOP. No optimal command, shortest distance or permutation ID enters this loss. The head computes every pair score but only the sampled move gets a predicted consequence. At test time it chooses a command, applies the learned transition and repeats until STOP or the budget. A separate replay checks the completed commands.

The model has 4,435 active FP32 values, of which only 98 changed. Python supplies the legal pairs, four cosine features, hard routing rule, distance metric, sampling and a full target. A scripted solution has access to a useful identity here. With unit vectors the change in squared distance for a swap is twice the increase in the sum of the two relevant cosines. We implemented that ordering in one tanh unit. Its near tie narrows the claim to learning a useful local rule. No teacher, external memory or multi-step search participated.

We added the normalized and authored controls **after seeing large training errors and before evaluating any plans**. The raw last minibatch MSE ranged from 43,098 to 84,439. The unit variant trained against effects on normalized vectors and reached 0.0043–0.0093. The scales differ. The smaller numerical loss did not yield better plans. Raw fits ran on a local RTX 3090. Unit fits ran on a CMP 170HX and two RTX 3090s, so this comparison also varies hardware.

## Decision and replication

Every fit through size 16 needed 99% shortest, no wrong stops or timeouts and at most five fewer shortest than the reference. Above three slots it also needed 25 percentage points more shortest multi-step plans than each of untrained, frozen-state, constant STOP and shuffled controls. The primary passed 8 of 12 cells, the normalized variant 7. Size 32 was a stress test. Independent replay of both splits and all six evaluation modes found no score or goal mismatches.

Use fresh directories. For each seed 11–13 under a GPU lease run `python -m experiments.exchange_predict FITS/jepa-11.npz RAW --seed 11`, and repeat with a separate UNIT output and `--unit`. Each produces gain and shuffled subdirectories. Under ROOT place the round 170 operators in fits, supervised heads in ref, RAW subdirectories as gain and shuffled, and UNIT subdirectories as unit and permuted respectively. Run `python -m experiments.exchange_predict_eval ROOT OUT --seed 11` per seed. The evaluator writes the authored head, runs development before primary and saves tapes. Use `audit` on each split and `decide` on the primary cells.

Four-slot training uses 512 states from seed 880000, command seed 915000, shuffle 915001, Adam 0.003, 1,500 updates, batch 64 and FP32 highest. Development uses seed 11. Held worlds use 915500 plus slot count with the [original sampling and action budget](exchange-plan.md).
