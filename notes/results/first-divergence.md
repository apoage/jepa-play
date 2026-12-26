# J271 · Controllers often walk past the goal

In **2,256 of 2,381 failed training episodes** across the 12 Glorot and
orthogonal fits, the first different action was to inspect edge 0 when
the script answered. The remaining 125 failures started with an answer
in place of inspection. These counts reuse the same 1,536 worlds across
fits. They describe first disagreements, not independent samples or proof
of a particular internal cause.

None of those fits cleared all three training strata. Even the lowest
per-fit share of missed answers among failures was 35/41 (85.4%).
The failure is already visible on familiar inputs, so testing more unseen
identities alone would not resolve it.

The original authored policy took a different route on 128 episodes
and solved all of them. In those cases it inspected the other branch at
the root instead of returning to that same root. All three authored starts
trained with imitation alone retained this behavior. An exact match to the
script can penalize a good action.

**Next decision.** Test an aligned difference between the current and goal
vectors as a feature inside the network. Compare against a coordinate
permutation and ordinary initialization. Leave the stopping decision and
operation sequence to the trained policy. Success would support an engineered
comparison feature. It would leave discovery of that feature open.

## Method and criteria

We replayed the [J267 policies](learned-choice.md) on the [J264 training
worlds](../../experiments/control_traces.py) using the restricted observation
and a fresh recurrent state for each episode. The environment provides the
cursor, bookmark, move results and 16-action cap. A correct answer requires
reaching the requested goal. Abstention requires inspecting the missing
indispensable edge. Only the neural step chooses an operation. We compared
its actions with a separately generated script after each episode.

Each stratum has 128 mirrored groups. Require at least 90% complete/missing
pairs and 90% whole groups correct per stratum. If all three fits for an arm
pass, examine identity transfer. If all fail, address decisions during training.
Mixed results leave stability open. Focus on one scripted action only when
it accounts for at least 60% of failures for each fit with at least 20
failures each. The script and original authored controller must solve all
episodes. Any failure without a divergence invalidates the run.

Both independently trained checkpoint sets produced identical reports
and decompressed logs. RO02 independently replayed 29,184 neural episodes
and 209,179 operations, confirming paired scores, first disagreements and
successful departures. The [JSON report](first-divergence.json) records
counts and [the runner](../../experiments/first_divergence.py) documents
the command. The first three numeric columns in the policy summary refer
to episode counts. The last three columns count first disagreements, including
any that still lead to success.

- Status: `ok`
- Train seed: `1201` (1536 episodes, cap 16)
- Script success: `1536/1536` (1.0000)
- Authored original success: `1536/1536` (1.0000)

## Per-arm verdicts (learned policies)

| Arm | Priority | Seeds passing all gates | Phase status |
| --- | --- | ---: | --- |
| `glorot_joint` | `train_time_causal_decision_fidelity` | 0/3 | `dominant_category:ANSWER` |
| `glorot_detached` | `train_time_causal_decision_fidelity` | 0/3 | `dominant_category:ANSWER` |
| `orthogonal_joint` | `train_time_causal_decision_fidelity` | 0/3 | `dominant_category:ANSWER` |
| `orthogonal_detached` | `train_time_causal_decision_fidelity` | 0/3 | `dominant_category:ANSWER` |

## Per-policy summary

| Policy | Correct | Failed | Departed & OK | Premature ANS | Bypassed ANS | After RETURN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `authored` | 1536 | 0 | 128 | 0 | 0 | 0 |
| `glorot_joint_s1301` | 1381 | 155 | 0 | 1 | 154 | 0 |
| `glorot_detached_s1301` | 1260 | 276 | 0 | 4 | 272 | 0 |
| `orthogonal_joint_s1301` | 1289 | 247 | 0 | 5 | 242 | 0 |
| `orthogonal_detached_s1301` | 1260 | 276 | 0 | 18 | 258 | 0 |
| `authored_joint_s1301` | 1231 | 305 | 0 | 0 | 305 | 0 |
| `authored_detached_s1301` | 1536 | 0 | 128 | 0 | 0 | 0 |
| `glorot_joint_s1302` | 1322 | 214 | 0 | 26 | 188 | 0 |
| `glorot_detached_s1302` | 1495 | 41 | 0 | 6 | 35 | 0 |
| `orthogonal_joint_s1302` | 1219 | 317 | 0 | 15 | 302 | 0 |
| `orthogonal_detached_s1302` | 1470 | 66 | 0 | 8 | 58 | 0 |
| `authored_joint_s1302` | 766 | 770 | 0 | 9 | 761 | 0 |
| `authored_detached_s1302` | 1536 | 0 | 128 | 0 | 0 | 0 |
| `glorot_joint_s1303` | 1461 | 75 | 0 | 6 | 69 | 0 |
| `glorot_detached_s1303` | 1405 | 131 | 0 | 2 | 129 | 0 |
| `orthogonal_joint_s1303` | 1291 | 245 | 0 | 1 | 244 | 0 |
| `orthogonal_detached_s1303` | 1198 | 338 | 1 | 33 | 305 | 0 |
| `authored_joint_s1303` | 776 | 760 | 1 | 1 | 757 | 3 |
| `authored_detached_s1303` | 1536 | 0 | 128 | 0 | 0 | 0 |
