# Does one demonstrated inspection transfer to two? (J456–458)

**Partial transfer, no fit passed.** Practice raised shallow pair success
from zero to 570/576 and deep pair success from zero to 313/576 on
Terminus. One fit solved only 3/192 deep pairs despite solving every
shallow pair. The best solved 172/192, one pair short of the 90% gate.
The same pattern recurred on RO02. This is evidence for an effect of
supervised practice at fixed size. Reliable reuse remains open.

## Design and attribution

Start with the 3,712 [mixed demonstrations](combination.md).
The [batch builder](../../experiments/tail_batch.py) adds the same 256
shallow worlds to each curriculum, seed 456000, 32 draws, delays 1 and
2, both sides, hit and miss. The stop demonstration abstains at the first
mismatch in both cases. The probe demonstration instead asks for one
inspection and answers on a hit or abstains on a miss. Observations and
prior actions agree through the mismatch decision. No second diagnostic
inspection is demonstrated. Stop has 30,016 valid steps and probe has
30,272. Labels and lengths both change. The stop target explicitly
teaches conservative refusal, so this is not a neutral training baseline.

The [fitter](../../experiments/tail_fit.py) trains from scratch with
the J444 schedule on 3,968 rows per epoch. Seeds 2901–2903, Adam 0.003,
16 epochs, batch size 64, 992 updates, FP32 highest matmul precision.
Of 15,727 entries, 8,623 are trained by supervision and 7,104 comparisons
are fixed. The same authored answer penalty applies at evaluation. Python
supplies the demonstrations, topology, fork, bookmark, exact lookup,
inspection feedback and deadline. The policy chooses every operation.
No teacher, forced prefix, depth input or evaluator search runs at test.

The [evaluation](../../experiments/tail_transfer.py) uses fresh
[hidden continuations](hidden-tail.md), seed 458000, 32 draws, delays
1–3, two orders and five modes. A pair requires both the reachable and
missing versions to succeed via the required evidence route. Uninspected
refusal fails. Budget is delay plus 13. Each fit sees the same 192 groups.

**Decision before scoring.** Each primary probe fit must solve at least
90% of shallow and deep pairs separately and 95% of immediate cases,
give zero unsupported answers and improve deep pairs by at least 20
percentage points over its matched stop fit. The observation-only probe
script must solve everything and both scripts must agree across arms.

## Results

All success columns are out of 192. The final three columns count
deep-hit trajectories on the required route reaching the first mismatch,
inspecting once and inspecting twice. Each fit showed the same first
inspection counts on shallow hits as on deep hits.

| Machine | Curriculum | Seed | Immediate | Shallow pairs | Deep pairs | Unsupported | Reached | Once | Twice |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Both | Stop | 2901 | 192 | 0 | 0 | 0 | 192 | 0 | 0 |
| Both | Stop | 2902 | 192 | 0 | 0 | 0 | 192 | 0 | 0 |
| Both | Stop | 2903 | 189 | 0 | 0 | 2 | 189 | 0 | 0 |
| Terminus | Probe | 2901 | 192 | 192 | 3 | 19 | 192 | 192 | 3 |
| Terminus | Probe | 2902 | 189 | 192 | 172 | 0 | 192 | 192 | 182 |
| Terminus | Probe | 2903 | 186 | 186 | 138 | 6 | 187 | 186 | 155 |
| RO02 | Probe | 2901 | 192 | 192 | 0 | 4 | 192 | 192 | 0 |
| RO02 | Probe | 2902 | 189 | 192 | 172 | 0 | 192 | 192 | 182 |
| RO02 | Probe | 2903 | 186 | 186 | 137 | 5 | 187 | 186 | 156 |

Both scripts matched across arms. Scripted investigation solved every
case and immediate refusal after a mismatch solved zero pairs. No run
timed out. Across 2,880 episodes per curriculum per machine, stop used
31,640 actions, 2,875 reads and 23,000 scanned rows. Probe used 34,701
actions locally and 34,634 remotely, with 2,880 reads and 23,040 scanned
rows each. Four of the 25 unsupported local probe answers were away
from the true goal. The other 21 skipped required evidence. All nine
unsupported remote probe answers reached the goal by an unaccepted route.

The first inspection is now reliable on familiar layouts. At the second
decision the recurrent state has changed and the mismatching vector is
fresh. Next, cross those inputs to separate their contributions to the
decision. This diagnostic cannot establish autonomous success.

## Reproduction and compatibility

Terminus used RTX 3090, JAX 0.12.2 and Optax 0.2.9. RO02 used CMP 170HX,
JAX 0.11.0 and Optax 0.2.8. Training batches and initial fingerprints
matched. The two machines trained independently on the same seeds and
evaluated the same worlds. They do not add independent test cases.

Preflight exposed a loader that recomputed the old 3,712-row batch.
Each loader now verifies its own batch before the shared checkpoint
checks. Both GPU loaders returned identical tensors for all 12 historical
J444 checkpoints. CPU regeneration of the initial fingerprint differed
from GPU training. Use the training backend to load weights. The CPU
can replay the action archives without regenerating weights.

Run each GPU command under the project lease. The runner fits both
curricula before evaluation when invoked as below.

```bash
set -e
mkdir -p .data/j456
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
for arm in stop probe; do
  orch-res run gpu -- .venv/bin/python -m experiments.tail_fit \
    --curriculum "$arm" --out ".data/j456/$arm"
done
orch-res run gpu -- .venv/bin/python -m experiments.tail_transfer \
  --probe .data/j456/probe --stop .data/j456/stop --out .data/j456/eval
```
