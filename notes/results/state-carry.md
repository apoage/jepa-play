# Does a plan survive a change of world? (J469–470)

**Two of three fits passed at both delays on both machines.** With the
whole recurrent state transplanted, the [frozen J465 controllers](persistence.md)
followed both donor choices in 752/768 quartets per machine. At delay 3,
fit 2903 passed 116/128, below the required 122. The universal transfer
criterion failed. The evidence supports a narrower claim that state can
carry a branch choice and a later lookup decision across new vectors
within this task. A hand-written register suffices.

## What moved

Each receiver previews two vectors against a goal. Memory availability
is visible only at reset. Clean and disconnected gap worlds present the
same later observations along a shared path. Switching preview order
reverses the winning branch while leaving the fork input unchanged.

After three model-selected inspections, before the first neutral input,
the [runner](../../experiments/state_carry.py) injects all 32 FP32 state
values from another world into the **same fit**. The receiver keeps its
own observations, environment and previous action. Donor vectors come
from a different seed. Four donors preserve both intended choices,
reverse only the branch, reverse only memory availability or reverse
both. Success requires following the donor even when that would be wrong
in the receiver. This is a causal diagnostic, not task completion.

The seven actions compete without masking. The harness stops at a
departure from the common route or at the first gap decision. It accepts
either branch at the fork. The target sequence is 3 + delay inspections
of edge 0, the donor's winning edge, edge 0 again, then READ if connected
or ABSTAIN otherwise. The last decision is never executed. No store
rows were scanned. Python supplies the intervention, route checks,
landmarks, action feedback and aligned answer penalty. No training,
teacher, decoder or rendering is involved.

## Fixed decision rule

Use receiver seeds 469000–469015, delays 1 and 3, both preview orders,
both goals and modes offline_gap and clean. Donor seed is receiver seed
plus 1,000. Flip the goal index and choose order to give the intended
side (order XOR goal). Evaluate all three J465 fits per machine at FP32
highest matmul precision. Require each fit at each delay to reach 95%
complete quartets, 95% unmodified joint decisions and a 20 percentage
point quartet gain over reset. Count failed prefixes as failures.

The reset control replaces state with the fit's learned initial state
at the same instant. One reset trace cannot satisfy all four mutually
exclusive targets. Its zero quartet score is guaranteed by design.
The natural control keeps the original state and targets the receiver.

## Results

Counts below matched between Terminus and RO02 using their respective
checkpoints on the same fixtures. Natural and complete are out of 128.
The other columns count correct individual decisions and exact joint
routes across 512 donor targets. Unreached decisions count as failures.

| Fit | Delay | Natural | Branch | Lookup | Joint | Complete |
|---|---:|---:|---:|---:|---:|---:|
| 2901 | 1 | 128 | 512 | 512 | 512 | 128 |
| 2901 | 3 | 128 | 508 | 512 | 508 | 124 |
| 2902 | 1 | 128 | 512 | 512 | 512 | 128 |
| 2902 | 3 | 128 | 512 | 512 | 512 | 128 |
| 2903 | 1 | 128 | 512 | 512 | 512 | 128 |
| 2903 | 3 | 127 | 500 | 496 | 484 | 116 |

**The grid repeats the same interventions.** For each fit, delay, seed
and goal, changing receiver order or availability permutes the four donor
assignments. Each distinct combination of injected state hash, later input
hashes and later actions occurred four times within these groups. The
complete counts reduce to 188/192 groups per machine, including 29/32
for 2903 at delay 3. Individual joint scores reduce to 760/768. The
same seeds also recur across fits and delays. These counts do not give
independent sample sizes. Each of the four donor conditions scored
760/768 by symmetry.

| Machine | Receiver decisions | Cached donor decisions | READ requests | Reset correct for receiver /768 | Reset donor hits /3072 |
|---|---:|---:|---:|---:|---:|
| Terminus | 35383 | 2304 | 1920 | 8 | 32 |
| RO02 | 35391 | 2304 | 1924 | 9 | 36 |

Most reset runs proposed SAVE at the fork, ending the diagnostic there.
The [scorer](../../experiments/state_carry_score.py) replays encoded inputs
and checks state hash bindings, truncation and action consistency. The
lead also checked reset digests against checkpoint arrays. Archived
hashes alone cannot reconstruct neural states. On development seed 1402
an authored controller retaining side and availability with prefix timing
passed 16/16 quartets. A random controller failed every start.

This result leaves open whether the two choices can be changed separately,
whether the representation crosses fits and whether the model can invent
a new procedure. The next step should distinguish these from replaying
one of four stored plans.

## Reproduction

Use the original backend for each machine's own checkpoints. Example on
Terminus with fresh output paths.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest orch-res run gpu -- .venv/bin/python -m experiments.state_carry --root .data/j464/treatment --out .data/j469/rows.jsonl
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.state_carry_score --rows .data/j469/rows.jsonl --out .data/j469/score.json
```
