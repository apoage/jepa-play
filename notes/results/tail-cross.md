# Does the second inspection fail because of state or input? (J459–460)

**The recurrent state mattered for seed 2901.** On Terminus this fit
missed 185 second inspections. Restoring the previous state recovered
185 decisions. Restoring only the previous observation recovered six.
Resetting to the initial state also recovered all 185. The experiment
cannot distinguish useful memory from a default tendency to inspect.
The other two seeds had too few misses for attribution.

## Test fixed before scoring

Use the frozen [probe fits](tail-transfer.md) on fresh deep-hit worlds
(seed 459000, 32 draws, delays 1–3, both orders). A first mismatch follows
a retrieved bridge. After INSPECT_0 a second mismatch presents a new
current vector. The goal and every other observation slot must be
byte-identical. The [runner](../../experiments/tail_cross.py) lets each
policy finish its trajectory untouched, retaining the inputs just before
the two decisions at zero-based steps delay + 8 and delay + 9.

Only trajectories following the literal evidence route through the first
extra inspection qualify. Let h1 and h2 be the two pre-decision states,
x1 and x2 the respective observations. Replay the same FP32 aligned step
on both natural combinations and verify the actions. Then evaluate
h1 with x2, h2 with x1 and initial h0 with x2. Python chooses the
intervention points. No substituted action executes. Each fit uses the
same learned 32-value state and 15,727-entry controller with authored
answer penalty as before. No teacher runs.

A miss means the second action was anything except INSPECT_0. Require
at least 32 misses per fit. Attribute to state if the state swap alone
recovers at least 80% of misses and the observation swap at most 20%.
Reverse those thresholds for vector attribution. Otherwise label mixed.
Use agreement among informative primary fits, with at least one required.
The [scorer](../../experiments/tail_cross_score.py) checks the grid and
replays actions and outcomes. Only the runner evaluates the actual logits.

## Counts

Each fit starts with 192 episodes. Columns show INSPECT_0 counts among
eligible trajectories, with counts on the missed subset in parentheses.
The first natural decision always inspects by selection.

| Machine | Seed | Eligible | Natural second | Misses | h1 with x2 | h2 with x1 | h0 with x2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Terminus | 2901 | 190 | 5 | 185 | 190 (185) | 7 (6) | 190 (185) |
| Terminus | 2902 | 192 | 186 | 6 | 192 (6) | 180 (3) | 192 (6) |
| Terminus | 2903 | 181 | 154 | 27 | 181 (27) | 146 (4) | 181 (27) |
| RO02 | 2901 | 191 | 0 | 191 | 191 (191) | 3 (3) | 191 (191) |
| RO02 | 2902 | 192 | 187 | 5 | 192 (5) | 180 (2) | 192 (5) |
| RO02 | 2903 | 183 | 154 | 29 | 183 (29) | 146 (6) | 183 (29) |

For 2901 the missed actions on Terminus were 167 abstentions, 16
INSPECT_1 and two answers. On RO02 they were 188 abstentions, two
INSPECT_1 and one answer. Every other miss was an abstention.
For 2901 the median INSPECT_0 logit minus its strongest competitor on
misses changed from −3.639 to +6.403 with h1, −3.557 with x1 and
+8.131 with h0 on Terminus. RO02 gave −4.384, +6.518, −4.237 and
+8.036 respectively. These are one-step margins on selected cases.

**Decision.** Prioritize the state update. A reset can also induce a
wrong inspection when the evidence calls for stopping. Preserve tests
where answering and abstaining are required. No claim of autonomous
recovery or a general cause across seeds follows from these swaps.

## Reproduction

Run each machine's own J457 probe checkpoints on its training backend.
Terminus used RTX 3090 and JAX 0.12.2, RO02 CMP 170HX and JAX 0.11.0.
The replication repeats the same worlds with independently trained fits.

```bash
mkdir -p .data/j459
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- .venv/bin/python -m experiments.tail_cross \
  --root .data/j456/probe --out .data/j459/rows.jsonl --held-out
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.tail_cross_score \
  --rows .data/j459/rows.jsonl --out .data/j459/score.json --held-out
```
