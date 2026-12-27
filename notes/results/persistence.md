# Can the same controller inspect again and retain familiar skills? (J464–467)

**All six new fits solved every repeated inspection. Four passed both
tasks.** The joint requirement failed on both machines. Seed 2901
abstained on the same two clean memory cases, scoring 190/192 where
191 were required. Keep this as evidence for a training intervention
and leave Gate B open. The hand-written observation script also solved
the inspection task perfectly.

## One change to training

Use the [J457 probe curriculum](tail-transfer.md) verbatim, including
the original stable objective. The [state intervention](tail-cross.md)
suggested testing whether the cell could learn to preserve its state
at the first mismatch. Add the [mean squared change](../../experiments/persistence_loss.py)
between successive post-step states at that decision, weight 1, averaged
over selected steps and 32 coordinates per minibatch. Both states get
gradients. Empty selections contribute zero. Training keys select
zero-based step delay + 8 in exactly the 256 appended demonstrations.
The following labels are 128 answers and 128 abstentions. There is no
demonstration of a second diagnostic inspection.

Use the same 3,968 rows, seeds 2901–2903, Adam 0.003, batch 64, 16 epochs,
992 updates, FP32 highest matmul precision. Compare to the original
frozen probe fits per machine. Each model has 8,623 trainable entries
and 7,104 frozen comparisons. At test time the model selects all actions
with no state intervention. The harness supplies feedback, landmarks,
the aligned answer penalty, exact lookup and the deadline. The loss
location is hand-selected. A change in the learned policy need not
mean that it stored useful history or discovered the operation.

## Joint decision fixed before scoring

On [hidden continuations](hidden-tail.md), seed 464000, 32 draws, delays
1–3 and both orders, require each new fit to solve at least 90% shallow
and deep pairs and 95% immediate cases with zero unsupported answers.
Each hit requires an answer and its matched miss requires abstention
after the evidence route. Deep count must hold or improve per fit and
gain at least five percentage points pooled per machine. Require matching
script traces and a perfect probe script.

The same frozen fit must also reach 99% overall and per [memory mode](retention.md),
make zero unsupported answers and zero reads across complete modes,
and lose at most one percentage point overall against its matched probe.
Use seeds 465000–465015, delays 1–3, both orders and goals, seven modes.
Score the two machines separately on identical worlds. No visual or
language test this round.

## Results

Counts show original probe → added state penalty. Each inspection column
has 192 trials per row. Unsupported counts cover 960 inspection episodes.
Memory has 1,344 episodes per row.

| Machine | Fit | Immediate | Shallow pairs | Deep pairs | Unsupported | Memory | Joint |
|---|---:|---:|---:|---:|---:|---:|---|
| Terminus | 2901 | 192 → 192 | 192 → 192 | 2 → 192 | 18 → 0 | 1344 → 1342 | fail |
| Terminus | 2902 | 190 → 192 | 192 → 192 | 172 → 192 | 0 → 0 | 1344 → 1344 | pass |
| Terminus | 2903 | 186 → 192 | 186 → 192 | 145 → 192 | 8 → 0 | 1342 → 1344 | pass |
| RO02 | 2901 | 192 → 192 | 192 → 192 | 1 → 192 | 4 → 0 | 1344 → 1342 | fail |
| RO02 | 2902 | 190 → 192 | 192 → 192 | 172 → 192 | 0 → 0 | 1344 → 1344 | pass |
| RO02 | 2903 | 185 → 192 | 185 → 192 | 133 → 192 | 10 → 0 | 1343 → 1344 | pass |

Deep pairs gained 257/576 on Terminus and 270/576 on RO02, with zero
losses. All 2,880 inspection episodes succeeded per machine. Familiar
memory gained two and lost two on Terminus, gained one and lost two on
RO02. Both new losses were clean cases at delay 3, seeds 465008 and
465013. All new fits respected complete-mode read and safety constraints.
The earlier [retention failure](retention.md) involved a different fit
on different worlds. Do not infer that seed 2903 was repaired there.

| Inspection cost | Actions | Reads | Rows scanned |
|---|---:|---:|---:|
| Terminus probe | 34693 | 2875 | 23000 |
| RO02 probe | 34638 | 2875 | 23000 |
| Each new arm | 35136 | 2880 | 23040 |

Every familiar-memory arm used 37,440 actions, 2,304 reads and 18,432
row scans, with no unsupported answers. Neither task had invalid actions
or timeouts. CPU replay reproduced both reports. A single additional
clean success would clear the failing per-mode count, making the result
sensitive to sample size. Keep the original threshold. The next useful
test should separate remembered evidence from a default inspection rule.

## Reproduction

Use each machine's own J457 probe checkpoints. Example on Terminus with
fresh output paths. The RO02 repeat used the leased CMP 170HX.

```bash
set -e
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- .venv/bin/python -m experiments.persistence_fit --out .data/j464/treatment
orch-res run gpu -- .venv/bin/python -m experiments.persistence_run --probe .data/j456/probe --treatment .data/j464/treatment --out .data/j464/eval
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.persistence_score --root .data/j464/eval --out .data/j464/score.json
```
