# Round 90 · Expression during frozen control

**Integration passed.** Each of six frozen J500 policies reproduced all 240 of its own sampled action sequences while emitting ordered operation text and 16 × 16 RGB tiles. A faithful stream can document a wrong decision. This adds no evidence of improved reasoning.

| Device | Episodes | Matched segments | Median time through final text | Median additional drain |
|---|---:|---:|---:|---:|
| RTX 3090 | 720 | 6,392 | 11.13 ms | 5.84 µs |
| CMP 170HX | 720 | 6,390 | 7.37 ms | 5.12 µs |

Each device used its own fits and reference archive. The totals need only match their own references. Timings are descriptive, after one warmup per policy. The drain measures remaining renderer work after text, not total rendering cost.

## Predeclared test

Run `python -m experiments.stream_replay --archive ARCHIVE --fit FIT --out OUT` on J500 reverse archives and fits, FP32 highest, seeds 2901–2903. Per fit use seed 500000, 32 offline branch-hit groups and the first group of each other offline mode plus all four connected modes at group zero, both delays and sides. Include seed 501000 across seven memory modes, three delays, two orders and both goals. Exclude old revision cases.

Require exact actions in every case, matching query and segment identity, action text, outcome and tile digest for every step. Separately block the first render on the first case per fit and require the trajectory to finish before release, then match the normal segments. All six controls passed. CPU recheck reconstructed the worlds and verified every archived action sequence, emitted segment and timing summary. The saved pixels permit digest checks. The post-drain verifier checks correspondence to latents.

The policy chooses actions. Python supplies the synthetic world, feedback, authored comparisons, stopping limits, fixed operation vocabulary and color projection. Reference actions are checked after execution. No teacher, training, free language or demonstrated image semantics.
