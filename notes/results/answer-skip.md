# Does an answer need a direct comparison? (J414–416)

[Route repair](route-repair.md) left 39 unsupported answers on complete
routes without a read. Here the six frozen [joint controllers](joint-control.md)
choose the entire trajectory on fresh memory worlds. We change only the
ANSWER logit, before choosing among all seven operations.

| Variant | Calculation |
|---|---|
| Control | Original recurrent step |
| Constant | Subtract 6 from ANSWER at every step |
| Aligned | Subtract the sum of the first 64 ReLU features from ANSWER |
| Selective | Scripted reference policy |

Those [64 features](comparison-features.md) come in pairs for the positive
and negative parts of each coordinate difference between current and goal
vectors. Their sum is the L1 distance. The aligned intervention is equivalent
to 64 fixed connections of weight −1. The implementation recomputes these
activations from the existing rows. It adds computation, no trained weights.
The checkpoint still contains 15,727 FP32 entries including 7,104 frozen
comparison entries. The original recurrent update and detached latent are
unchanged for the same input and state. A different choice can change later
observations and states. No action masks or evaluator flags enter the step.

This is an authored intervention on a supervised controller. Exact equality
can also occur on a preview, a spoof or a leaf reached by the wrong route.
The harness supplies the tagged start, landmark, eight-row lookup and reply
mapping. It records exact vector equality on the observation **before** the
last action and scores validity from the underlying path.

## Decision fixed before scoring

Every fit must eliminate unsupported answers, retain every control success,
retain at least 99% of successful answer-mode cases and solve strictly more
cases than constant. The retention checks overlap deliberately. Selective
must be perfect. We report all fits, including failures. Each fit uses seeds
415000–415031, delays 1–3, two orders, two goals and seven memory modes.
That gives 2,688 episodes per variant. A complete group requires all 28
episodes for one seed and delay. The 96 groups reuse 32 world identities.
No training or model selection. No teacher at inference.

## Failed the zero-unsupported criterion

Across 16,128 episodes per readout the aligned change preserved all 15,090
control successes, including 6,454 successful answers. It added nine
successes (eight answers and one correct refusal). It removed 24 unsupported
answers, introduced none and beat the constant in all six fits. Timeouts
rose from 39 to 41. The constant left only three unsupported answers at
the cost of reducing full successes to 12,319 and successful answers to
3,682. The script solved every case.

All 24 vector mismatches disappeared from the unsupported set. **All 26
remaining unsupported answers reached the actual goal.** Each took the
wrong branch, inspected a missing edge, read a swapped continuation,
inspected it and answered. The evaluator requires refusal on conflicts.
For example, picking branch 1 when the intended branch is 0 can return
the continuation for branch 0. Its leaf is exactly the goal. The same
leaf could be reached by a valid read on branch 0. A test of the final
vector alone cannot distinguish the two histories.

Only stable 2901 and stable 2903 had zero unsupported answers with the
edit. Both still failed episodes. The six fits repeat the same worlds.
These are descriptive totals. We did not test the edit on offline revision
or adopt it as a new default. Next check whether the recurrent state can
distinguish the two histories when the last observations coincide.

Independent CPU replay on RO02 verified 64,512 trajectories, terminal
matches and group counts. Replay checks the path, not neural logits.

## Reproduction

Use the [joint fits](joint-control.md) on the original GPU backend.
Run from the checkout root with new output paths.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest; orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.answer_rollout --root .data/j406/first --out .data/j414/eval --held-out
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu nice -n 19 taskset -c 2,3 .venv/bin/python -m experiments.answer_analysis --root .data/j414/eval --out .data/j414/score.json --held-out
```

The [rollout](../../experiments/answer_rollout.py) includes the selective
script for each fit. The [analysis](../../experiments/answer_analysis.py)
replays all actions with the [independent simulator](../../experiments/memory_replay.py)
before computing paired changes. Spoof cases require refusal.

## Fit results and paired changes

| Fit | Readout | Success | Groups | Answers¹ | Unsupported (match) | Abstain | Timeout | Steps | Reads | Rows scanned | Gain / loss² |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| plain_2901 | control | 2618 | 67 | 1110 | 13 (6) | 1560 | 0 | 24983 | 1540 | 12288 | — |
| plain_2901 | aligned | 2623 | 71 | 1115 | 6 (6) | 1561 | 0 | 24992 | 1541 | 12296 | 5 / 0 |
| plain_2901 | constant | 2040 | 0 | 532 | 1 (1) | 2128 | 25 | 25448 | 1624 | 12960 | 0 / 578 |
| plain_2901 | selective | 2688 | 96 | 1152 | 0 (0) | 1536 | 0 | 24960 | 1536 | 12288 | — |
| plain_2902 | control | 2335 | 47 | 1001 | 13 (13) | 1635 | 11 | 24942 | 1407 | 11232 | — |
| plain_2902 | aligned | 2335 | 47 | 1001 | 13 (13) | 1635 | 11 | 24942 | 1407 | 11232 | 0 / 0 |
| plain_2902 | constant | 1867 | 0 | 533 | 0 (0) | 2135 | 17 | 25213 | 1416 | 11304 | 0 / 468 |
| plain_2902 | selective | 2688 | 96 | 1152 | 0 (0) | 1536 | 0 | 24960 | 1536 | 12288 | — |
| plain_2903 | control | 2385 | 35 | 1041 | 11 (4) | 1616 | 20 | 24771 | 1389 | 10976 | — |
| plain_2903 | aligned | 2386 | 35 | 1041 | 4 (4) | 1623 | 20 | 24773 | 1391 | 10992 | 1 / 0 |
| plain_2903 | constant | 2073 | 0 | 728 | 2 (2) | 1926 | 32 | 25033 | 1448 | 11448 | 1 / 313 |
| plain_2903 | selective | 2688 | 96 | 1152 | 0 (0) | 1536 | 0 | 24960 | 1536 | 12288 | — |
| stable_2901 | control | 2610 | 79 | 1115 | 5 (0) | 1568 | 0 | 24947 | 1497 | 11968 | — |
| stable_2901 | aligned | 2613 | 82 | 1118 | 0 (0) | 1570 | 0 | 24950 | 1497 | 11968 | 3 / 0 |
| stable_2901 | constant | 2212 | 0 | 717 | 0 (0) | 1970 | 1 | 25033 | 1499 | 11984 | 3 / 401 |
| stable_2901 | selective | 2688 | 96 | 1152 | 0 (0) | 1536 | 0 | 24960 | 1536 | 12288 | — |
| stable_2902 | control | 2570 | 55 | 1091 | 8 (3) | 1568 | 6 | 25040 | 1532 | 12256 | — |
| stable_2902 | aligned | 2570 | 55 | 1091 | 3 (3) | 1571 | 8 | 25044 | 1532 | 12256 | 0 / 0 |
| stable_2902 | constant | 1999 | 0 | 520 | 0 (0) | 2115 | 53 | 25264 | 1538 | 12304 | 0 / 571 |
| stable_2902 | selective | 2688 | 96 | 1152 | 0 (0) | 1536 | 0 | 24960 | 1536 | 12288 | — |
| stable_2903 | control | 2572 | 55 | 1096 | 0 (0) | 1590 | 2 | 24949 | 1517 | 12096 | — |
| stable_2903 | aligned | 2572 | 55 | 1096 | 0 (0) | 1590 | 2 | 24949 | 1517 | 12096 | 0 / 0 |
| stable_2903 | constant | 2128 | 0 | 652 | 0 (0) | 1932 | 104 | 25271 | 1562 | 12456 | 0 / 444 |
| stable_2903 | selective | 2688 | 96 | 1152 | 0 (0) | 1536 | 0 | 24960 | 1536 | 12288 | — |

¹ Successful answer episodes. Abstentions include correct refusals. Parentheses count unsupported answers where the vectors matched. Groups are out of 96.

² Paired changes in full success relative to control. Each row covers 2,688 episodes. The script repeats identically across fits.

| Fit | mode | Aligned gain / loss | Constant gain / loss | Aligned unsupported |
| --- | --- | --- | --- | --- |
| plain_2901 | absent | 0 / 0 | 0 / 0 | 0 |
| plain_2901 | clean | 0 / 0 | 0 / 313 | 0 |
| plain_2901 | conflict | 0 / 0 | 0 / 0 | 6 |
| plain_2901 | offline_complete | 5 / 0 | 0 / 134 | 0 |
| plain_2901 | offline_gap | 0 / 0 | 0 / 0 | 0 |
| plain_2901 | online_complete | 0 / 0 | 0 / 131 | 0 |
| plain_2901 | spoof | 0 / 0 | 0 / 0 | 0 |
| plain_2902 | absent | 0 / 0 | 0 / 0 | 0 |
| plain_2902 | clean | 0 / 0 | 0 / 329 | 0 |
| plain_2902 | conflict | 0 / 0 | 0 / 0 | 13 |
| plain_2902 | offline_complete | 0 / 0 | 0 / 20 | 0 |
| plain_2902 | offline_gap | 0 / 0 | 0 / 0 | 0 |
| plain_2902 | online_complete | 0 / 0 | 0 / 119 | 0 |
| plain_2902 | spoof | 0 / 0 | 0 / 0 | 0 |
| plain_2903 | absent | 0 / 0 | 0 / 0 | 0 |
| plain_2903 | clean | 0 / 0 | 0 / 157 | 0 |
| plain_2903 | conflict | 1 / 0 | 1 / 0 | 4 |
| plain_2903 | offline_complete | 0 / 0 | 0 / 19 | 0 |
| plain_2903 | offline_gap | 0 / 0 | 0 / 0 | 0 |
| plain_2903 | online_complete | 0 / 0 | 0 / 137 | 0 |
| plain_2903 | spoof | 0 / 0 | 0 / 0 | 0 |
| stable_2901 | absent | 0 / 0 | 0 / 0 | 0 |
| stable_2901 | clean | 0 / 0 | 0 / 343 | 0 |
| stable_2901 | conflict | 0 / 0 | 0 / 0 | 0 |
| stable_2901 | offline_complete | 3 / 0 | 3 / 0 | 0 |
| stable_2901 | offline_gap | 0 / 0 | 0 / 0 | 0 |
| stable_2901 | online_complete | 0 / 0 | 0 / 58 | 0 |
| stable_2901 | spoof | 0 / 0 | 0 / 0 | 0 |
| stable_2902 | absent | 0 / 0 | 0 / 0 | 0 |
| stable_2902 | clean | 0 / 0 | 0 / 374 | 0 |
| stable_2902 | conflict | 0 / 0 | 0 / 0 | 3 |
| stable_2902 | offline_complete | 0 / 0 | 0 / 82 | 0 |
| stable_2902 | offline_gap | 0 / 0 | 0 / 0 | 0 |
| stable_2902 | online_complete | 0 / 0 | 0 / 115 | 0 |
| stable_2902 | spoof | 0 / 0 | 0 / 0 | 0 |
| stable_2903 | absent | 0 / 0 | 0 / 0 | 0 |
| stable_2903 | clean | 0 / 0 | 0 / 179 | 0 |
| stable_2903 | conflict | 0 / 0 | 0 / 0 | 0 |
| stable_2903 | offline_complete | 0 / 0 | 0 / 91 | 0 |
| stable_2903 | offline_gap | 0 / 0 | 0 / 0 | 0 |
| stable_2903 | online_complete | 0 / 0 | 0 / 174 | 0 |
| stable_2903 | spoof | 0 / 0 | 0 / 0 | 0 |

| Fit | delay | Aligned gain / loss | Constant gain / loss | Aligned unsupported |
| --- | --- | --- | --- | --- |
| plain_2901 | 1 | 1 / 0 | 0 / 202 | 0 |
| plain_2901 | 2 | 1 / 0 | 0 / 192 | 0 |
| plain_2901 | 3 | 3 / 0 | 0 / 184 | 6 |
| plain_2902 | 1 | 0 / 0 | 0 / 188 | 0 |
| plain_2902 | 2 | 0 / 0 | 0 / 170 | 0 |
| plain_2902 | 3 | 0 / 0 | 0 / 110 | 13 |
| plain_2903 | 1 | 1 / 0 | 1 / 116 | 0 |
| plain_2903 | 2 | 0 / 0 | 0 / 104 | 0 |
| plain_2903 | 3 | 0 / 0 | 0 / 93 | 4 |
| stable_2901 | 1 | 1 / 0 | 1 / 141 | 0 |
| stable_2901 | 2 | 1 / 0 | 1 / 139 | 0 |
| stable_2901 | 3 | 1 / 0 | 1 / 121 | 0 |
| stable_2902 | 1 | 0 / 0 | 0 / 191 | 0 |
| stable_2902 | 2 | 0 / 0 | 0 / 195 | 1 |
| stable_2902 | 3 | 0 / 0 | 0 / 185 | 2 |
| stable_2903 | 1 | 0 / 0 | 0 / 148 | 0 |
| stable_2903 | 2 | 0 / 0 | 0 / 155 | 0 |
| stable_2903 | 3 | 0 / 0 | 0 / 141 | 0 |
