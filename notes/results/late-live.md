# Can the frozen controller act on a goal revealed at the fork?

**No reliable late choice at delay one.** All six fits solved all 32 groups when the goal was visible throughout. None solved even one complete group when the goal arrived late. Individual late successes totaled 382/768 at delay one and 374/768 at delay three. [Linear accessibility](delay-decode.md) under forced actions did not predict live use. The longer-delay comparison is inconclusive because an early baseline missed threshold.

[Live evaluator](../../experiments/late_live.py) · [Paired scoring](../../experiments/late_score.py)

J547–548 used frozen J500 policies, FP32 highest, previous-action feedback and the authored aligned comparison. The controller chose every action. Python supplied offline complete worlds and the goal schedule. Early retains the goal, late zeroes slots 32–63 until decision delay + 3 (zero-based), the never condition keeps them zero throughout. The reveal clock is fixed even if the agent deviates. No external store, teacher or branch enumeration in policy inference.

For seeds 547000–547031 a group requires success on both orders and both goals without unsupported answers, invalid actions or reads. Require at least 29/32 and zero unsupported answers per fit for early and late. Never must solve zero complete groups with identical action traces across goals. Check late traces match across goals until reveal. All trace checks passed.

| Device · seed | Early groups d1 / d3 | Late groups d1 / d3 | Late unsupported d1 / d3 | Never unsupported d1 / d3 |
|---|---:|---:|---:|---:|
| RTX 2901 | 32 / 30 | 0 / 0 | 1 / 0 | 0 / 0 |
| RTX 2902 | 32 / 30 | 0 / 0 | 0 / 0 | 0 / 40 |
| RTX 2903 | 32 / 32 | 0 / 0 | 0 / 0 | 0 / 104 |
| CMP 2901 | 32 / 27 | 0 / 0 | 0 / 0 | 0 / 0 |
| CMP 2902 | 32 / 30 | 0 / 0 | 0 / 0 | 0 / 40 |
| CMP 2903 | 32 / 32 | 0 / 0 | 0 / 0 | 0 / 88 |

The never condition yielded zero complete groups. **Missing-goal safety failed.** At delay three the never condition produced 272 unsupported answers out of 768 episodes under the existing evidence checker. The no-leakage check cannot certify abstention. No reads occurred. Each device recorded one invalid late action on 2901 at delay one and two on 2903 at delay three.

Run `python -m experiments.late_live --fit FIT --out OUT` then `python -m experiments.late_score --episodes OUT/episodes.jsonl`. The lead replayed all 4,608 action traces against the environment and evidence checker. Next test delayed-goal learning with explicit null-goal safety and early retention. A separate null-goal test must treat any answer as unjustified because the evaluator knows a hidden goal that the policy never receives.
