# J295 · Remembering when to read

**The joint gate failed.** A recurrent controller learned to choose a branch, request a missing link, inspect the reply and stop across fresh vector identities at the two trained delays. One extra intervening step exposed a failure of route consistency. No fit passed all delays. This is imitation on a tagged graph. Predictive learning and autonomous discovery remain open.

| Fit | Delay 1 | Delay 2 | Delay 3 | Delay 3 episodes | Unsupported answers | Legacy | Calls / scanned rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2501 | 32 | 32 | 28 | 888/896 | 0 | 31 | 1538 / 12288 |
| 2502 | 30 | 30 | 23 | 866/896 | 3 | 32 | 1541 / 12288 |
| 2503 | 32 | 32 | 3 | 657/896 | 37 | 31 | 1569 / 12552 |

Each delay counts whole groups out of 32. Each group requires both preview orders × both goals × seven memory conditions. Legacy counts all eight [interior stopping](interior-stop.md) cases per graph out of 32. Calls include disconnected attempts, which scan zero rows. The unsupported answers all occurred at delay 3. Fresh vectors were paired across delays, fits and interventions. These are repeated measurements on 32 worlds.

## What failed

Of 40 unsupported answers, four stopped before the fork. **All 36 others reached the real goal leaf through the wrong branch and a swapped reply.** In 22 cases the policy chose side 1 instead of side 0. In 14 it tried side 1 one step early, then took side 0 instead of side 1. In both paths the store supplied the other branch's continuation. A test of final goal equality would have accepted these answers. No direct goal spoof elicited an answer.

This does not isolate a general inability to check evidence. The demonstrations always choose the correct branch. They never teach recovery from a mistaken branch followed by a plausible reply. Before adding parameters, test whether the same frozen policy retains the original commitment through a read and whether intervening on that state changes verification. A reply with no distinguishable contradictory observation still needs a trust assumption.

## Protocol and attribution

Before scoring, every fit had to pass at least 29 groups at each delay and 29 legacy graphs, make zero unsupported answers and beat each weaker control by at least 20 percentage points in whole groups. The selective script had to be perfect. It was. Always reading on a gap, never reading, erasing connectivity and resetting at the fork each cleared zero whole groups. This strict conjunction makes a single condition failure decisive. For example always reading still solves 768/896 episodes per delay.

The environment supplies a start tag, two previews, neutral steps, a fork landmark, two links per branch, a bookmark and a cursor. Connectivity appears only at reset. At the fork the model must take the side whose preview matched the goal. The harness hides both outgoing bridge edges in gap cases. Complete routes require no reads online or offline. A disconnected gap requires abstention. Connected gaps require exactly one READ at the locally observed gap. A clean reply needs a further local inspection and answer. A missing key requires abstention. A swapped continuation or direct preview spoof requires inspection and abstention.

READ performs an exact eight-row scan at the current vector. The harness maps returned vectors to two local continuation addresses or an inert node. It supplies neither arbitrary learned key generation nor independent provenance. The network selects all seven operations without masking. The scorer sees node identities after actions. A legacy READ fails immediately. The script supplies training targets and the landmark convention. The paired controls support use of state and connectivity within this task.

The same frozen weights emitted operation text and asynchronous visuals for all 28 cases per fit at seed 296000, delay 3. All 875 segment identities and digests matched the detached latents and action replay, including errors. Summed text-loop times per fit were 200, 187 and 183 ms excluding drain. These are descriptive warm timings. Outputs are operation templates.

## Reproduce

J295–298 form one round. FP32, 15,727 parameters including 7,104 frozen signed comparison entries. J273 aligned initialization from scratch with zero READ weights and bias, Adam 0.003, batch 64, 16 epochs, masked action cross-entropy only. J280's 3,072 demonstrations plus 2,688 scripted memory episodes from seeds 295000–295047 at delays 1 and 2. Test seeds 296000–296031, legacy seed 297000. No fit selection. Training batch SHA-256 was `49c5bd905756f68756effc7386dc6ca7fde7493be9ad4419cc140adf2d37b76c`.

Use fresh output paths. The original CPU load failed the initial fingerprint check before scoring. CUDA regenerated all three initial fingerprints exactly. Use the training backend for verification.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
orch-res run gpu -- taskset -c 4-7 .venv/bin/python -m experiments.memory_fit --data-dir .data/j295/first
orch-res run gpu -- taskset -c 4-7 .venv/bin/python -m experiments.memory_score --data-dir .data/j295/first --output .data/j295/eval
python3 experiments/memory_replay.py .data/j295/eval/s*.jsonl
```

Independent CPU replay on RO02 checked all 48,384 memory traces against the action grammar. Episode successes, whole groups and unsupported answers matched for every variant and delay. Replay checks consequences of actions, not neural computation.
