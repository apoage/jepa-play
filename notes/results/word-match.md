# Can two learned scalars connect a synonym to a frozen controller? (J447–449)

**More correct answers, more unsupported answers. All three fits failed.**
On answerable synonym episodes the adapter improved success from 465
to 1,331 of 1,728. Across all 4,032 synonym episodes unsupported answers
rose from 8 to 67. A fixed cosine threshold solved 1,442 answerable cases
and produced 183 unsupported answers. Learning did not beat the simple
control on answerable success. This is a word comparison test. It gives
no evidence of sentence understanding or a general connector.

## What changed

We reused the three aligned [J425 controllers](coordinate-view.md) with
15,727 FP32 entries each, including 7,104 frozen comparisons and 8,623
previously trained entries, plus the 64 fixed answer-penalty connections.
All controller weights stayed frozen. These are separate from the
[combined-practice fits](combination.md).

The [adapter](../../experiments/word_match.py) compares the current vector
with the goal at every step. For cosine similarity c, the learned weight is
sigmoid(9.615602 c − 5.476453). We add that fraction of the difference
between goal and current to the current vector. The goal and all other
observation slots stay fixed. Raw leaves the input alone. Hard uses 1 when
c ≥ 0.5 and 0 otherwise. Reversing the labels negated both fitted parameters.

Only the slope and intercept were optimized. Both fits started at zero,
with 500 full-batch Adam updates at 0.05 on binary cross entropy. The
64 comparisons used the [old vocabulary](aliases.md), pairing each of
32 synonym queries with both possible canonical words in its world.
No action, state, episode or reward entered fitting. Python supplies the
comparison form, observation layout, fixed projection, landmark and exact
lookup. The recurrent policy chooses all seven actions without masks.

## Decision fixed before scoring

For each fit the learned adapter must reach 90% overall synonym success,
85% in every mode, zero unsupported synonym answers and 95% exact-name
success. On answerable synonyms it must beat both raw and reversed by
20 percentage points and beat swapped queries by 40 points. Require 90%
projected nearest-cosine accuracy to interpret a failure downstream.
Claim a learning advantage over hard only with all gates passed and a
further five points per fit on answerable synonyms without more unsupported
synonym answers.

Frozen MiniLM embedded 64 fresh isolated words offline. The old and new
word lists are disjoint. We intentionally repeated the 16 world layouts
(seeds 439000–439015), two orders, two goals, three delays and seven modes.
Each run crossed exact, synonym and swapped prompts with four adapters
and three fits. The 48,384 episodes reuse just 32 new synonym decisions.
The [runner](../../experiments/word_run.py) uses FP32 highest matmul
precision. No teacher runs during rollout.

## Vocabulary check

Nearest cosine selected the correct word on 32/32 comparisons in 384
dimensions and 31/32 after projection to 32 dimensions (seed 438000).
The hard threshold accepted 29/32 correct and 4/32 competing projected
pairs. Ranking two candidates and judging one in isolation are different
tasks. The controller receives no candidate list.

## Results

Each row reuses the same worlds. Unsupported counts cover every synonym
mode. Answerable and swapped columns count successes in the three
answerable modes. Exact uses the original canonical goal.

| Fit | Adapter | Synonym /1,344 | Answerable /576 | Unsupported | Exact /1,344 | Swapped /576 |
|---|---|---:|---:|---:|---:|---:|
| 2901 | Raw | 799 | 193 | 3 | 1,340 | 3 |
| 2901 | Learned | 1,134 | 452 | 36 | 1,306 | 20 |
| 2901 | Hard | 1,155 | 485 | 70 | 1,292 | 36 |
| 2901 | Reversed | 0 | 0 | 1,344 | 2 | 0 |
| 2902 | Raw | 584 | 96 | 0 | 1,342 | 0 |
| 2902 | Learned | 1,098 | 420 | 13 | 1,336 | 7 |
| 2902 | Hard | 1,157 | 480 | 50 | 1,294 | 31 |
| 2902 | Reversed | 0 | 0 | 1,344 | 1 | 0 |
| 2903 | Raw | 599 | 176 | 5 | 1,306 | 5 |
| 2903 | Learned | 1,115 | 459 | 18 | 1,299 | 13 |
| 2903 | Hard | 1,118 | 477 | 63 | 1,255 | 36 |
| 2903 | Reversed | 24 | 3 | 1,231 | 66 | 27 |

All learned fits missed the overall, mode and safety criteria. Their weakest
mode was clean lookup at 140, 116 and 143 successes of 192 respectively.
All cleared the exact-name and answerable advantage thresholds.

**Post-hoc check.** Group synonym rows by which projected canonical
cosines meet 0.5. Both candidates qualified on four queries. Those four
accounted for 165 of 183 unsupported hard answers and 53 of 67 learned
ones. On the 25 queries where only the target qualified, hard solved
1,339/1,350 answerable cases with zero unsupported answers across modes.
On the three where neither qualified it solved 0/162 answerable cases.
These are associations across repeated words. The adapter acts throughout
the trajectory, so this does not isolate a final-step effect. Park this
single-candidate adapter. Preserve both observations for a future test
of whether the core can compare competing evidence over time.

## Reproduction

Use the rotated J425 checkpoints, old J438 inputs and cached teacher.
Run each GPU command under the project lease with preallocation disabled.
Use the teacher environment only for preparation. The [CPU scorer](../../experiments/word_score.py)
replays all traces. Terminus RTX 3090 (JAX 0.12.2) and RO02 CMP 170HX
(JAX 0.11.0) produced byte-identical JSONL and scores using the same
weights and inputs. RO02 also checked all 48,384 raw terminal matches.
This repeats inference only.

```bash
mkdir -p .data/j447
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- .venv/bin/python -m experiments.word_match \
  --train .data/j438/inputs.npy --out .data/j447/params.npz
HF_HUB_OFFLINE=1 orch-res run gpu -- .venv-teacher-gpu/bin/python -c \
  'from experiments.word_match import prepare; prepare(".data/j447/inputs.npy")'
orch-res run gpu -- .venv/bin/python -m experiments.word_run \
  --root .data/j424/first --out .data/j447/rows.jsonl --inputs .data/j447/inputs.npy \
  --params .data/j447/params.npz --held-out
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.word_score \
  --rows .data/j447/rows.jsonl --out .data/j447/score.json \
  --inputs .data/j447/inputs.npy --held-out
```
