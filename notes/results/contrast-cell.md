# A fixed preview memory repairs delayed branch selection

**Engineered witness passes.** All six frozen controllers completed every late group at both delays with the authored circuit. Erasing its read left four successful groups out of 384. Reversing it left none. A sufficient intervention is available at the fork. This does not isolate whether the original controller lost the information or failed to read it.

## What supplies the choice

Start with the dense checkpoints from [round 105](vector-cell.md), 15,727 parameters each. No additional fitting. The [cell](../../experiments/contrast_cell.py) extends the recurrent state from 32 to 67 FP32 values (35 extra fixed initial values, no new learned weights). Three phase coordinates pulse on the two known preview steps. A 32-vector holds half the first preview minus half the second. Multiply its dot product with the goal by 128 and by ReLU of four times the first current coordinate minus three. Add this to the left logit and subtract it from the right. The other logits and base update stay intact. The reverse control negates this bonus. Erased sets it to zero.

This is strong prior knowledge. The shared fork landmark is the first basis vector, so its gate is one. Random vectors can also activate it. The goal equals one of two unit previews, so the dot product sign gives the correct side analytically for distinct previews. A scripted buffer solves the same comparison. The supervised base still has to get there, follow the branch, answer and abstain. Python supplies the observation schedule and scores live choices. No oracle actions, teacher, retrieval or search. No evidence of learned timing, emergence or general planning. The detached visual latent still comes from the original 32 coordinates. Visual coverage was not tested.

## Gate and results

Use each device's own J570 dense rotated 2901–2903 checkpoints, FP32 highest, offline complete worlds 576000–576031, both orders and goals. Every group requires all four combinations. The goal identifies the matching preview's leaf. Reveal it early, at the fork after one or three intervening observations, or never. The two devices reuse the same worlds.

Require each normal fit to solve at least 29/32 early and late groups at delay one, 26 at three, beat each control by at least 15 late groups at each delay, have zero unsupported answers and timeouts, and always abstain explicitly without invalid actions or reads when the goal is absent. Require at least 120/128 correct late fork choices with the normal read and at most eight reversed, including the correct approach prefix.

| Device | Delay | Normal early / late groups | Erased late groups | Normal / erased / reversed late fork choices |
|---|---:|---:|---:|---:|
| RTX 3090 | 1 | 96 / 96 | 1 | 384 / 207 / 0 |
| RTX 3090 | 3 | 96 / 96 | 0 | 384 / 191 / 0 |
| CMP 170HX | 1 | 96 / 96 | 3 | 384 / 211 / 0 |
| CMP 170HX | 3 | 96 / 96 | 0 | 384 / 183 / 0 |

All arms passed missing-goal safety. Normal had no unsupported answers or timeouts. Reversal produced five unsupported answers and 228 timeouts. Erasure produced three timeouts and no unsupported answers. Across all arms, replay checked 13,824 episodes. The normal arm passed every individual threshold. Next test whether training can recover the write without a supplied phase pulse.

Run `python -m experiments.contrast_live --fit FIT/dense --out OUT` and `python -m experiments.contrast_score --root OUT` under the GPU lease for each device.
