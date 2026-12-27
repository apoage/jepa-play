# J348–350 · A perfect first probe followed by repetition

**Continuous reuse failed in all three fits.** Each frozen predictor
chose the correct first sensor in all 2,048 cases. Each then repeated
that choice every time. It succeeded in all 1,024 cases where the same
side worked again and failed in all 1,024 cases that required a switch.
The simple repetition script produced identical choices.

Resetting the recurrent state between requests restored perfect choices
with the same weights. The second stream therefore contains enough
evidence for the policy when it starts from its initial state. Carrying
state across the boundary changes the outcome. The test does not identify
a particular memory coordinate, a faulty gate or a missing representation.
The model had only trained on one request at a time.

## Fresh paired decisions

Each row covers 2,048 episodes. The first two rows each describe the
identical counts of three separate fits. The last three rows show the
controls trained on shuffled responses. The second column of counts
uses only cases reaching a second decision.

| Policy | First hits | Second hits / reached | Same side /1,024 | Switch /1,024 | Groups /128 | Wrong repeats | Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Continuous, each fit | 2,048 | 1,024 / 2,048 | 1,024 | 0 | 0 | 1,024 | 4,096 |
| Reset, each fit | 2,048 | 2,048 / 2,048 | 1,024 | 1,024 | 128 | 0 | 4,096 |
| Equality script | 2,048 | 2,048 / 2,048 | 1,024 | 1,024 | 128 | 0 | 4,096 |
| Repeat first | 2,048 | 1,024 / 2,048 | 1,024 | 0 | 0 | 1,024 | 4,096 |
| Shuffled 2501 | 1,020 | 511 / 1,020 | 382 | 129 | 0 | 381 | 3,068 |
| Shuffled 2502 | 924 | 464 / 924 | 408 | 56 | 0 | 406 | 2,972 |
| Shuffled 2503 | 1,040 | 520 / 1,040 | 467 | 53 | 0 | 467 | 3,088 |

No policy selected a non-sensor operation. A wrong repeat counts a
second miss on the same side as the successful first inspection.
Across 22,528 episodes the policies executed 41,896 calls. A separate
RO02 CPU check reconstructed packet outcomes and agreed on all counts
above. The recorded fingerprints matched the previous evaluation
before and after rollout. Replay did not repeat neural inference.

Next compare practice on connected requests with the same observations
and outcomes presented with a boundary reset during training. Test both
continuously on fresh pairs. Preserve the first decision as a separate
criterion. A training benefit alone cannot establish that the core can
choose when to discard information.

## What transfers

The six frozen [sensor predictors](sensor-choice.md) each have 15,727
FP32 entries. They saw single decisions during training. Three learned
to predict the response to a randomly sampled action. Their matched
controls trained on outcomes shuffled within each action. No weights
changed for this experiment.

The [environment](../../experiments/probe_pair.py) reveals a left
sensor label and a request, then two distractors and a decision marker.
At that marker the core selects the largest of seven logits without an
action mask. Only the matching sensor delivers a packet. The correct
side at each stage is its order bit XOR its goal bit.

A first miss ends the episode. A hit makes a new request available,
with new labels, distractors and a second marker. The [rollout](../../experiments/probe_rollout.py)
takes the recurrent state after the first marker directly into the next
frame. The reset control restores the same model's initial state before
the new request. Each executed neural decision costs four recurrent
steps. One script uses label equality at both stages. The other solves
the first request and repeats that choice.

The harness defines the preference for packets, schedules both decisions
and enforces access. The requests are independent apart from access.
There is no need to anticipate the second request to choose the first
sensor. Success would show reuse under continuous state. Planning and
learned stopping remain separate tests.

## Frozen criteria

We paired consecutive seeds from 348000 through 348255, starting each
pair with the even seed. A group requires both packets in all 16
combinations of orders and goals. Each policy faces 128 groups or 2,048
cases. Half require changing sides. Both same-side and changed-side
denominators include first misses. Cases within a group reuse identities
and the same first frame stream occurs under four second conditions.

Each observed fit must pass 116 groups or more, solve at least 90% of
each side condition and beat both repetition and its shuffled counterpart
by at least 26 groups. Interpretation requires each reset fit to pass at
least 116 groups, equality to pass all and repetition to pass none.
The [verifier](../../experiments/probe_score.py) checks coverage, packet
outcomes, termination, action consistency on shared prefixes, reset
independence and stable parameter fingerprints.

## Reproduction

Use the frozen J346 fits on their training backend and a fresh output directory.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.probe_rollout .data/j345/first .data/j348/first
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.probe_score .data/j348/first >.data/j348/score.json
```
