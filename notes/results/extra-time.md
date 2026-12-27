# Does the controller stop if given four more actions? (J450–451)

**Every eligible timeout recovered. Forced abstention tied.** On fresh
worlds, 150 local conflict trajectories and 73 RO02 trajectories timed
out after taking the required route through contradictory evidence.
All ended in abstention with extra time. No clean case timed out, so an
authored rule that abstained at timeout matched the model on every case.
Only three of six fits passed the full criterion. Gate B stays open.

## Fixed comparison

The [runner](../../experiments/extra_time.py) reuses the [mixed fits](combination.md)
without training. These are 15,727-entry supervised recurrent controllers
with the same fixed answer penalty, previous inspection feedback and
seven unmasked choices. Python supplies the branch structure, landmarks,
bookmark, exact lookup and termination limit. The limit is invisible to
the policy. Only the budget changed, from delay plus 9 to delay plus 13.
Both runs start from reset. No clock, restart at failure or forced prefix
enters policy evaluation.

Seed 450000, 32 draws, delays 1–3, two orders, clean and conflicting
replies. Each fit sees the same 192 pairs. Terminus RTX 3090 used its
own three J444 fits (JAX 0.12.2), RO02 CMP 170HX its independently trained
fits (JAX 0.11.0). Both used FP32 highest matmul precision. The machines
repeat worlds and training seeds. They add no independent test cases.

The [scorer](../../experiments/extra_score.py) replays both archives and
checks identical actions and outcomes through the original stopping point.
Require the literal ordered route through inspection of the retrieved
successor, zero invalid operations, then ANSWER at the goal for clean or
ABSTAIN for conflict. Extra actions after the prefix are allowed.
An answer outside this definition counts as unsupported. The control
appends ABSTAIN to a timeout and leaves all other outcomes intact.

Per fit require at least 90% extended conflict success, 95% extended clean
success, 75% recovery among conflict timeouts with the prefix (empty is
inconclusive) and zero unsupported answers. Each fit must pass.

## Counts

Clean success stayed unchanged. Clean and conflict columns are out of
192 each. Forced scores are for conflict. Cost is additional actions
beyond the original budget. All extra runs added zero reads. Every
run had zero invalid operations. There were no remaining timeouts.

| Machine | Seed | Clean | Conflict base | Extended | Forced | Recovered | Cost | Unsupported | Pass |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Terminus | 2901 | 191 | 94 | 191 | 191 | 97/97 | 106 | 1 | No |
| Terminus | 2902 | 192 | 162 | 192 | 192 | 30/30 | 30 | 0 | Yes |
| Terminus | 2903 | 174 | 151 | 174 | 174 | 23/23 | 23 | 0 | No |
| RO02 | 2901 | 191 | 153 | 191 | 191 | 38/38 | 48 | 0 | Yes |
| RO02 | 2902 | 192 | 178 | 192 | 192 | 14/14 | 14 | 0 | Yes |
| RO02 | 2903 | 178 | 157 | 178 | 178 | 21/21 | 21 | 0 | No |

**Trace audit.** All 576 conflict cases per machine ended with ABSTAIN.
The required route matters. In 18 local pairs and 15 remote pairs the
policy abstained at the missing edge before reading. One additional
local pair (2901, draw 30, delay 2, order 1) skipped the required first
branch. Its clean answer reached the goal and failed the route criterion.
This explains the one unsupported answer. It was not a false destination.

The timeout rule needed one action per timeout. The policy needed two
on nine local and ten remote timeouts and one on the rest. The extra
actions show delayed stopping. They establish no advantage over a default
refusal. A stronger test should require different decisions after the
same amount of work and make an early refusal costly.

## Reproduction

Use each machine's own J444 mixed directory. Example for Terminus:

```bash
mkdir -p .data/j450
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- .venv/bin/python -m experiments.extra_time \
  --root .data/j443/mixed --base .data/j450/base.jsonl \
  --extra .data/j450/extra.jsonl --held-out
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.extra_score \
  --base .data/j450/base.jsonl --extra .data/j450/extra.jsonl \
  --out .data/j450/score.json --held-out
```
