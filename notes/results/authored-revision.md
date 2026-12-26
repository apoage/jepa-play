# J327–328 · A written recurrent update can revise the plan twice

**Both capacity tests passed.** One authored cell matched the reference
script on 4,608 live episodes. On 2,048 supplied sequences it matched
every required action through the fork, including all 1,024 sequences
with two updates. A one-bit script ties the cell. The construction shows
that the current architecture can express this procedure. The weights
encode the rule directly, so learning and emergence remain open.

## Live decisions

| Controller | Complete groups at each of six delays | Reads | Refusals | Unsupported answers |
| --- | ---: | ---: | ---: | ---: |
| Authored neural | 32/32 | 2,304 | 1,536 | 0 |
| Reference script | 32/32 | 2,304 | 1,536 | 0 |
| Script keeping its first choice | 0/32 | 2,304 | 1,536 | 768 |

The last script makes exactly the same number of reads. Its errors on
reversals show why counting requests alone misses the key decision.
The authored controller answered 3,072 times. Memory access in these
episodes depended on its own actions.

## Supplied observations

| Condition | Exact groups | Exact sequences |
| --- | ---: | ---: |
| Single reply | 128/128 | 512/512 |
| Single reply with extra delay | 128/128 | 512/512 |
| Two replies | 128/128 | 1,024/1,024 |

The [learned controllers](two-updates.md) failed every complete double
group on a different set of seeds. The present result rules out an
absolute capacity barrier for this task at this size. It cannot identify
why training failed or establish a paired improvement. The next test
should withhold part of the solution and measure whether an authored
operation helps acquire the missing behavior across initializations.

The parameter fingerprint stayed fixed. A separate CPU checker on RO02
reconstructed the required actions from the factors and verified all
6,656 recorded traces. It did not rerun inference. The same 32 seeds
recur across the tests, so these traces are dependent.

## What is inside the cell

The [builder](../../experiments/authored_revision.py) writes a deterministic
15,727-entry FP32 parameter tree for the unchanged [seven-action
step](../../jepa_play/read_action.py). No training, decoder, teacher or
runtime script selects its actions. The first 64 ReLUs preserve the
aligned comparison rows from J273. Their sum is the L1 distance D
between current and goal vectors.

One state coordinate starts near the side-zero choice (−1). A pulse
derived from the start landmark marks the second preview. That pulse or
a successful reply opens a gate when D is small. With trigger strength T
the update fraction is sigmoid(24 × (T − D − 0.5)). The candidate
tanh(−24 × side) reverses the sign. Thus the same operation records a
second-preview match and reverses the choice on a matching reply. A
second matching reply can reverse it again. Other coordinates remember
availability, a pending read and the previous fork. The controller chooses
from all seven logits at each step. INSPECT_0 wins by default.

This replaces the scalar command in [J311](regenerative-bit.md) with
an engineered detector. The simulator still supplies standardized
landmarks, the preview order in time, exact goal copies, availability
and reply flags, the lookup service and the action semantics. The
circuit depends on marker coordinates being well separated from random
vectors. Similar distractors, changes in preview timing or noisy matches
can break it. Branches beyond this grammar remain untested.

## Frozen protocol

Development used 1402. [Evaluation](../../experiments/authored_eval.py)
uses fresh seeds 328000–328031 with reset per case. The live task crosses
each seed with delays (1,1), (1,2), (2,1), (2,2), (1,3), (3,1), two
preview orders, two goals and six modes. Both clean modes require no read.
An online keep or flip requires one read and a correct answer. An absent
reply requires a read then refusal. Offline uncertainty requires refusal
without a read. The winning side is order XOR goal XOR flip. Require
at least 29/32 complete groups of 24 per delay, exact script actions
in every complete group and zero unsupported answers.

The separate [supplied test](two-updates.md) uses the same identities
with two initial delays and two goals. Require at least 116/128 groups
in each condition with every action correct through the fork. The harness
inserts both replies in the double condition even if a read is skipped.
These observations share a key. This is not a live two-source test.
Neither task measures discovery of the rule, general reasoning or
learned predictive dynamics.

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.authored_eval --output .data/j328/first
```

Use a new output directory. Exit 1 indicates at least one missed gate.
