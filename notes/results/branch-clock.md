# J260-clock-control: Stateless Clock Shortcut & Restricted Observation Audit

- **Seed**: `1001` (DEV only; pilot seeds 1101-1103 never accessed)
- **Pairs per stratum**: `16` (mirrored -> 4 episodes/group)
- **Input hash**: `ed6dcb5bcd3f1925`
- **Pack dim**: `78` (`current_vec[32], goal_vec[32], last_action[6], last_outcome[7], remaining_frac[1]`, restricted only)
- **Budget**: `16` ops/episode
- **Replay verified episodes**: `1536`

## Predeclared Gates

- **Shortcut confirmed (raw)**: `True` (all strata >=90%: `True`, margin over best fixed on `return_challenge`: `50.00%`)
- **Restriction validated**: `True` (scripted 100% quartets both views: `True`, restricted clock `return_challenge` <=50%: `True`, 0 quartets: `True`, equality checks passed: `True`)

## Indistinguishability Checks (restricted `pack(obs)`)

- Same-root `SAVE` vs `RETURN` equal: `96/96`
- Initial mirror state equal: `96/96`

## Results by View, Policy, and Stratum

| View | Policy | Stratum | Pair Acc | Quartet Acc | Complete | Missing | Timeout | Invalid | Revisits | Return@Wrong1st | Premature | Mean Ops |
|------|--------|---------|----------|-------------|----------|---------|---------|---------|----------|-----------------|-----------|----------|
| raw | stateless_clock | direct | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0 | 1.50 | 100.0% | 0.0% | 6.50 |
| raw | stateless_clock | deep | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0 | 0.75 | 100.0% | 0.0% | 6.25 |
| raw | stateless_clock | return_challenge | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0 | 0.75 | 100.0% | 0.0% | 8.75 |
| raw | fixed_left | direct | 50.0% | 0.0% | 50.0% | 50.0% | 0.0% | 0 | 0.00 | 0.0% | 50.0% | 2.50 |
| raw | fixed_left | deep | 50.0% | 0.0% | 50.0% | 50.0% | 0.0% | 0 | 0.00 | 0.0% | 50.0% | 3.00 |
| raw | fixed_left | return_challenge | 50.0% | 0.0% | 50.0% | 50.0% | 0.0% | 0 | 0.00 | 0.0% | 50.0% | 4.50 |
| raw | fixed_right | direct | 50.0% | 0.0% | 50.0% | 50.0% | 0.0% | 0 | 0.00 | 0.0% | 50.0% | 2.50 |
| raw | fixed_right | deep | 50.0% | 0.0% | 50.0% | 50.0% | 0.0% | 0 | 0.00 | 0.0% | 50.0% | 3.00 |
| raw | fixed_right | return_challenge | 50.0% | 0.0% | 50.0% | 50.0% | 0.0% | 0 | 0.00 | 0.0% | 50.0% | 4.50 |
| raw | scripted_backtrack | direct | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0 | 0.75 | 100.0% | 0.0% | 5.25 |
| raw | scripted_backtrack | deep | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0 | 0.75 | 100.0% | 0.0% | 6.25 |
| raw | scripted_backtrack | return_challenge | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0 | 0.75 | 100.0% | 0.0% | 8.75 |
| restricted | stateless_clock | direct | 50.0% | 0.0% | 50.0% | 50.0% | 0.0% | 0 | 0.00 | 0.0% | 50.0% | 3.50 |
| restricted | stateless_clock | deep | 50.0% | 0.0% | 50.0% | 50.0% | 0.0% | 0 | 0.00 | 0.0% | 50.0% | 4.00 |
| restricted | stateless_clock | return_challenge | 50.0% | 0.0% | 50.0% | 50.0% | 0.0% | 0 | 0.00 | 0.0% | 50.0% | 5.50 |
| restricted | fixed_left | direct | 50.0% | 0.0% | 50.0% | 50.0% | 0.0% | 0 | 0.00 | 0.0% | 50.0% | 2.50 |
| restricted | fixed_left | deep | 50.0% | 0.0% | 50.0% | 50.0% | 0.0% | 0 | 0.00 | 0.0% | 50.0% | 3.00 |
| restricted | fixed_left | return_challenge | 50.0% | 0.0% | 50.0% | 50.0% | 0.0% | 0 | 0.00 | 0.0% | 50.0% | 4.50 |
| restricted | fixed_right | direct | 50.0% | 0.0% | 50.0% | 50.0% | 0.0% | 0 | 0.00 | 0.0% | 50.0% | 2.50 |
| restricted | fixed_right | deep | 50.0% | 0.0% | 50.0% | 50.0% | 0.0% | 0 | 0.00 | 0.0% | 50.0% | 3.00 |
| restricted | fixed_right | return_challenge | 50.0% | 0.0% | 50.0% | 50.0% | 0.0% | 0 | 0.00 | 0.0% | 50.0% | 4.50 |
| restricted | scripted_backtrack | direct | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0 | 0.75 | 100.0% | 0.0% | 5.25 |
| restricted | scripted_backtrack | deep | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0 | 0.75 | 100.0% | 0.0% | 6.25 |
| restricted | scripted_backtrack | return_challenge | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0 | 0.75 | 100.0% | 0.0% | 8.75 |

## Deterministic Ceiling under Restricted Input

For mirrored complete depth-3 worlds (`return_challenge`) under the restricted observation contract (`last_action` zeroed, `remaining_frac` zeroed, `OUTCOME_RESTORED` mapped to `OUTCOME_SAVED`), returning to the root produces a packed observation identical to the one emitted immediately after `SAVE` at the root. A deterministic memoryless policy must therefore take the exact same first-branch action (`INSPECT_0` or `INSPECT_1`) after `RETURN` as it did after `SAVE`. Because the losing branch has no path to the goal, on the mirrored world where that fixed choice is the losing side, the policy cannot reach the goal. Without a root bookmark it cannot return at all. This limits any deterministic memoryless policy to at most 50% pair accuracy and 0% quartet accuracy on balanced mirrored `return_challenge` groups. This argument does not claim a universal ceiling for stochastic policies, generalization, or learned reasoning.

## Replication and decision

The original worker report and the lead replay agreed on all counts. The
[saved report](branch-clock.json) adds actions and outcomes for every episode.
RO02 reproduced all 1,536 action and outcome traces and all scores. Only the
input hash differed. Comparing all 224 generated node vectors across NumPy
2.5.5 locally and 2.3.5 remotely gave a maximum absolute difference of
8.94 × 10⁻⁸. These are development cases shared across policies.

Use the restricted input for the pilot. Each quartet contains a complete
world, its missing-edge counterpart and both versions with the root labels
swapped. Score all four together. Count a restore to the root as a revisit.
A clock and the distinct restore signal together were sufficient for the
stateless control. This comparison does not isolate their individual effects.
