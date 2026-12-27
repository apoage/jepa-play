# The controller learns how similarity affects seven actions

**Pass on fixed preview timing.** Six fits solved every early and late group at both delays. The readout learned the sign and action routing. The supplied inner product, fixed preview positions and prior training with an authored read remain important constraints.

## Computation and provenance

Start with each device's own [J584 normal writer](learned-write.md) and frozen base, rotated 2901–2903. At each step the [cell](../../experiments/read_cell.py) computes the dot product between the updated accumulator and goal. It multiplies that scalar by the updated base state with a 1 appended. A learned 7 × 33 matrix maps the resulting vector to additive corrections for all seven logits. The original engineered branch bonus is disabled. A zero goal produces zero correction by construction, so missing-goal safety is inherited. A scripted buffer can solve this comparison.

Only 231 values learn this round. The checkpoint holds 15,727 frozen base values, 33 frozen writer parameters, 32 fixed zeros for the extra initial state and 231 readout values (16,023 total). Recurrent state stays at 64. Python supplies the training paths and observations. The live policy chooses every action without teacher, store, action masks or candidate enumeration. No general planning or learned similarity claim. The detached visual latent still uses the base state. This experiment did not measure expression or connected-memory retention.

## Protocol

[Train](../../experiments/read_fit.py) from a zero map using full-batch valid-step action cross-entropy, Adam 0.05, 500 updates, FP32 highest, seeds 588000–588063, delays one and two. Under supplied observations the map only changes logits, so training can precompute frozen states. [Evaluate](../../experiments/read_live.py) live on 589000–589031 at delays one and three. Each strict group requires both orders and both goals to reach the matching preview's destination. Goals are available early, at the fork or never. The same test worlds recur across fits and devices.

Every fit must solve at least 29/32 early and late groups at delay one, 26 at three, beat each control by at least 15 late groups per delay and make at least 120/128 late fork decisions correctly including the approach. Require no unsupported answers or timeouts, explicit safe abstention without reads or invalid actions on absent goals and at most eight correct reversed forks. Reverse negates similarity. Erased sets it to zero. Shuffled trains an independent map with the goal rolled by one coordinate in the dot product.

## Results

| Device | Delay | Early / 96 | Late / 96 | Reversed late | Erased late | Shuffled late |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3090 | 1 | 96 | 96 | 0 | 0 | 2 |
| RTX 3090 | 3 | 96 | 96 | 0 | 0 | 1 |
| CMP 170HX | 1 | 96 | 96 | 0 | 1 | 1 |
| CMP 170HX | 3 | 96 | 96 | 0 | 0 | 0 |

Normal made all 1,536 late fork decisions correctly. Reverse made two. Every arm passed missing-goal safety. Normal recorded no unsupported answers or timeouts. Reverse recorded six and 280 respectively, erased one and four, shuffled zero and nine. Replay checked 18,432 episodes. Both machines used the same batch hash and every frozen array matched its source. A development fixture initially generated training seed 588000 with mocked weights. It was corrected to DEV seeds before fitting. No held-out cases were used for that check.

Run `python -m experiments.read_fit --fit FIT/normal --out READ` on J584 outputs, then `python -m experiments.read_live --fit READ --out OUT` under the GPU lease. Next test whether the memory follows a displaced start marker.
