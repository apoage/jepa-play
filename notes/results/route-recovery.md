# Round 187 · An unexpected exchange breaks learned state repair

**Two of twelve comparisons passed.** The same sensor readings let a nearest-neighbor rule solve every case. The new learned repair is unsafe to substitute for the [two-state comparison](undo-move.md). It even changed 113 clean command sequences, including 14 wrong stops. Retain the geometric rule as an explicit control.

## The new decision

A requested exchange addresses slots i and j. A redirected actuator exchanges j with a third slot without revealing its address. The only post-action observations are the two usual noisy readings at i and j. A 65-value network estimates the participants from the previous latent state, comparing each slot with each reading. The frozen JEPA transport updates the belief from those inferred flags. The learned decision head chooses another action or STOP. No list of possible next states, search, forced participant count or permutation repair is supplied.

The model has 4,500 active values. The simulation supplies a fixed 32 × 8 projection, feedback on every move, the two addresses, log squared projected distances, address equality and max pooling over readings. In the programmatic control each reading identifies its nearest prior slot. When the addresses differ, both slots are marked. The rule exploits a single actual exchange that touches at least one requested location. It would lack information about changes affecting only unobserved slots.

## Correct STOP after redirection

| Slots and inputs | Fit 11 | Fit 12 | Fit 13 | Nearest, each fit |
|---|---:|---:|---:|---:|
| 5 random | 256 | 0 | 5 | 256 |
| 5 named | 253 | 9 | 22 | 256 |
| 8 random | 255 | 19 | 19 | 256 |
| 8 named | 254 | 13 | 34 | 256 |

Each cell uses 256 worlds. The same draws are reused across fits. The following totals count runs across fits and inputs. A collision counts a run with at least one inferred update that sent a prior slot to multiple destinations.

| Learned repair | Correct | Wrong STOP | Timeout | Exact first participants | Collision |
|---|---:|---:|---:|---:|---:|
| Clean | 2,964 | 14 | 94 | 3,022 | 128 |
| Miss | 2,972 | 11 | 89 | 3,016 | 117 |
| Redirect | 1,139 | 4 | 1,929 | 1,020 | 90 |

The previous two-state approach solved all clean and missed cases, then only 39 of 3,072 redirected runs. Initial weights solved one redirected run and shuffled training solved none. The nearest rule solved all 3,072 per condition. A correct final arrangement does not prove that the first change was reconstructed. Fit 13 on eight named slots solved 34 redirected worlds and identified the first participants exactly in zero. The full gate passed only for fit 11 on five random and eight named slots.

## Reproduce

Run `python -m experiments.route_sensor ROOT/ops ROOT/fit` on a leased GPU. Use the [round 186 layout and canonical bank](replan.md), placing the latter at `ROOT/bank.npy`. Run `python -m experiments.route_recovery ROOT NEW_OUTPUT --dev` and repeat in a fresh directory without the flag. FP32 highest. The predictor and command head are frozen. Only the shared 2 → 16 tanh → 1 network trains. It uses a sigmoid during fitting and positive logits at inference. The loss is predicted next latent state MSE against the stopped encoded outcome, without participant labels. Adam 0.01, 2,000 steps, batch 64, seeds 11–13. Train on 512 random four-slot worlds, seed 950000, sensor shuffle 950001. Normal, dropped and redirected executions are equiprobable. In training and development redirection exchanges i with the third slot. In primary it exchanges j instead.

Development uses seed 11, batch 16. For N slots, primary worlds use 950500 + N, nonzero cyclic left shifts 950600 + N, sensor noise 950700 + N (Gaussian standard deviation 0.02), and the unrequested slot 950800 + N. Only the first command may fail. Allow N + 3 ticks including STOP. Require identical attempted first commands, at least 99% correct STOP and exact first participants separately in every learned condition, zero wrong stops, identical clean tapes to the two-state model, and at least 25 percentage points more correct redirected runs than each initial, shuffled and two-state control. Independent NumPy replay checked the world draws, physical states, learned and shuffled decisions, all source pointers on active moves, counts and verdicts.

## Review follow-up

A blind independent implementation reproduced every cell. It flagged an attribution problem. A permutation can still be the wrong permutation. We therefore also compared every active pointer with the actual physical predecessor. In 2,052 of the 3,072 redirected runs the first pointer map was already wrong. Across whole runs there was at least one wrong map in 128 clean, 117 missed and 2,053 redirected runs. The geometric control made no such errors. These extra checks leave the original gate unchanged. They do not isolate an advantage from the frozen predictor, and the fault occurred only once per run.
