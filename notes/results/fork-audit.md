# J317 · The revision rule already fails on training worlds

**Prioritize learning the conditional choice.** All three controllers
matched every demonstrated action before the fork on all 1,024 training
episodes per fit. Even with the correct history supplied, two fits solved
zero complete training quartets. The third solved 241/256. The architecture
can express useful conditional behavior on this task, but training has
not made it reliable across initializations.

| Fit | Training supplied | Training autonomous | Fresh supplied | Fresh autonomous |
| --- | ---: | ---: | ---: | ---: |
| 2501 | 0 | 0 | 0 | 0 |
| 2502 | 0 | 0 | 0 | 0 |
| 2503 | 241 | 241 | 216 | 207 |

Each column counts complete quartets out of 256. Zero quartets can coexist
with many correct individual choices. On training episodes, fits 2501,
2502 and 2503 first diverged at the fork 512, 471 and 15 times respectively.
Every other training trajectory matched its demonstration to the end.
The fresh scripted control solved all 256 supplied quartets. Keeping the
initial choice and using only the reply each solved zero.

This rules out earlier action mistakes as the explanation for the training
failures. It leaves open whether the recurrent state fails to preserve the
initial choice or the policy fails to combine it with the reply. The result
does not establish that the loss, capacity or memory timescale is the
cause. Test optimization at fixed size before increasing delays.

Independent CPU replay on RO02 checked all 6,144 saved trajectories,
their outcomes, first disagreements and quartet totals. When the prefix
matched the demonstration it also checked that the autonomous fork action
equaled the supplied-history choice. Replay validates the recorded actions
and scoring. It does not recompute the neural states.

## What this separates

Use the [round 27 controllers](revision-choice.md) exactly as frozen.
For each world the [audit](../../experiments/fork_audit.py) runs two
separate histories from reset. In one, the model chooses all actions
and must meet the original episode criteria. In the other, a demonstration
advances the simulator and requests the correct read. The recurrent cell
receives only packed observations up to and including the fork. We score
its unmasked seven-way action there, before it sees either leaf. This
second score gives no credit for autonomous retrieval or stopping.

For each seed, delay pair and goal, vary preview order and whether the
reply says keep or reverse. All four decisions must succeed together.
The four final observations are identical. Only the two previews and the
reply can differ in the observed histories. These are correlated tests
on 32 worlds per split. We use only the two hit modes at familiar delays
(1,1), (1,2), (2,1) and (2,2). No conclusions about refusal, longer delays
or integrated expression follow.

The prespecified priority was acquisition if any fit missed 90% on
training quartets with the prefix supplied. Otherwise prioritize transfer
if any fit dropped at least 20 percentage points on fresh supplied histories.
If all fresh supplied scores reached 90% but any dropped at least 20 points
in autonomous operation, investigate the rest of the trajectory. Otherwise
the comparison is inconclusive. The closed-loop criterion includes
answering after the fork, so this last gap can also reflect stopping errors.

## Reproduction

FP32, 15,727 entries, fit seeds 2501–2503. Training worlds 313000–313031,
fresh worlds 317000–317031. Use the existing J314 CUDA checkpoints and a
new output directory. No parameter updates.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.fork_audit --data-dir .data/j314/first --output .data/j317/first
```
