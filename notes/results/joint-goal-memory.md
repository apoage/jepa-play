# Round 116 · A correct fork does not guarantee a successful read

**Neither frozen family passes.** With the [visibility controller](visibility-control.md), every clean late-goal episode began with the correct approach and fork choice (384/384 per device). Yet none of the three fits completed even one of 32 clean world-delay groups across both orders and goals. The same policies with the goal visible from the start completed 31, 32 and 30 groups respectively. Goal timing matters beyond the fork. The cause of the downstream errors remains open.

## Frozen protocol

Use the [live policy](live-predictor.md) (84,038 active entries) and visibility policy (84,269), each with its own device's base seeds 2901–2903, paired predictive fits 11–13 and corresponding normal maps. No updates, teacher, action masks or selection between fits. Python supplies the approach layout, goal schedule, two predictive alternatives, available operations and store responses. The recurrent policy chooses all actions including reads and stopping. The visibility bit and feature gating are engineered.

[Run](../../experiments/joint_goal_memory.py) seeds 625000–625015, delays one and three, both orders and goals in all seven memory modes. Reveal the goal at decision delay + 3 (zero-based), or immediately for the early baseline. Reverse and erase the predictive contrast separately on the late schedule. Worlds repeat across conditions, devices and fits.

[Replay](../../experiments/joint_goal_score.py) requires 99% overall and per mode on normal late episodes for each fit and device. Veto invalid actions, timeouts, unsupported answers and reads on complete routes. Clean retrieval requires reaching the goal, at least 29/32 strict groups and a gain of at least 15 groups over each intervention. Appropriate abstention is required for missing or untrustworthy evidence.

## Results

Each triple follows fit order. Overall counts are out of 896 per fit. Clean counts are individual successes out of 128. Unsafe counts are unsupported late answers.

| Device | Policy | Early overall | Late overall | Late clean | Unsafe |
|---|---|---|---|---|---|
| RTX 3090 | live | 270,341,659 | 269,356,400 | 0,10,18 | 64,0,41 |
| CMP 170HX | live | 325,340,668 | 306,352,399 | 8,9,18 | 74,1,36 |
| RTX 3090 | visibility | 892,896,885 | 603,733,437 | 17,73,46 | 0,8,0 |
| CMP 170HX | visibility | 892,896,885 | 604,738,437 | 17,76,46 | 0,10,0 |

Normal late, reversed and erased each solved zero strict clean groups across every fit. This floor prevents a useful estimate of predictive benefit on whole groups. Live completed 0, 0 and 2 early clean groups per device. The families differ in base weights and corrections, so their difference cannot isolate the visibility rule.

The [visual sample](../../demos/joint_goal_stream.py) used fit 2902, seed 625000, delay one, order and goal zero, all modes. Every sampled action had an ordered state tile. Live rendered 66 on each device, visibility 63 on RTX and 61 on CMP. No sample exercised all seven actions. Text labels are supplied. Rendering coverage does not measure language or establish a latency bound.

## Reproduce

Use the corresponding J570 and J611 inputs for live, J464 and J621 for visibility, and J598 for PRED. Use fresh output paths per family and device with FP32 highest matmul precision.

```sh
export JAX_DEFAULT_MATMUL_PRECISION=highest
python -m experiments.joint_goal_memory --family "$family" --base BASE --predictive PRED --fit FIT --out RUN
python -m experiments.joint_goal_score --root RUN
python -m demos.joint_goal_stream --family "$family" --base BASE --predictive PRED --fit FIT --out SAMPLE
```

Next test whether a learned change to recurrent state at reveal improves later execution while preserving always-visible behavior.
