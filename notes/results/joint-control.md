# One controller for revision and retrieval (J406–409)

## Question and decision

Can one set of frozen weights both [revise an offline plan](revise.md)
and [request and inspect missing information](memory-control.md)?
Both tasks use the same seven unmasked actions. Each episode starts from
the same learned initial state. The memory world has a distinctive start
vector and exposes availability once. This permits recognizing the task.
The test does not require continuous operation across requests.

Before scoring, each training condition had to pass both earlier tests
at every delay in all three fits, make zero READ calls on complete memory
routes and preserve the expression stream. For each of delays 1, 2 and 3:

* Revision requires at least 29/32 complete six-case groups, at least
  90% switch/gap witnesses and a ten percentage point efficiency lead over
  fixed-left. No invalid operations, reads or rejected answers. The expert
  must be perfect and fixed-left must reach 5/6 efficiency.
* Memory requires at least 29/32 complete 28-case groups, zero unsupported
  answers and a twenty point group advantage over each of always reading
  on a gap, never reading, erasing connectivity and resetting at the fork.
  The selective script must be perfect. Groups cross two preview orders,
  two goals and seven memory conditions. A swapped continuation and a
  direct goal spoof are detectable here. An indistinguishable lie remains
  outside the test.

## What the model and harness do

The 15,727-parameter cell selects operations, including when to save, return,
read, answer or abstain. There are 7,104 frozen comparison parameters.
The harness supplies the fork landmark, two routes, bookmark, operation
budget, demonstrations and eight-row exact lookup at the current vector.
It maps replies to local continuations. The policy does not generate
arbitrary query keys. Offline revision has no store. A READ there fails.
Neither task runs a teacher at inference.

Train from scratch on 1,344 revision episodes (seed 406000, 112 worlds)
and 1,344 memory episodes (seeds 406200–406223), delays 1 and 2, padded
to 12 frames. Plain uses valid-action cross-entropy. Stable adds mean
squared state change between consecutive neutral steps at delay 2 with
weight 1. Training metadata selects these steps and never enters the
policy. Both arms use FP32 highest precision, Adam 0.003, batch 64,
16 epochs, seeds 2901–2903 and final weights only. Revision evaluation
uses seed 408000. Memory uses seeds 408100–408131. At delay 3 a separate
expression audit covers 28 memory and six revision cases per fit. It
compares actions to replay without rendering, verifies segment identity
and detached latent tile digests, and times template text before drain.

## Neither condition passed

Stable passed revision in two fits and plain in one. **All six fits gave
unsupported answers in memory episodes.** Four also called READ on complete
routes. Stability training improved memory group counts at delay 3 in each
matched seed, yet the best fit reached only 22 of 32 required groups at
that delay (threshold 29). A group fails on any single error across its
28 episodes. Counts across delays reuse world identities.

| Condition | Seed | Efficient revision /576 | Revision groups by delay /32 | Memory groups by delay /32 | Memory episodes /2688 | Unsupported by delay | Complete-route calls | All calls / rows scanned |
|---|---:|---:|---|---|---:|---|---:|---|
| Plain | 2901 | 574 | 32/31/31 | 31/25/15 | 2607 | 2/2/18 | 6 | 1538 / 12296 |
| Plain | 2902 | 474 | 30/28/5 | 28/22/3 | 2337 | 0/0/16 | 0 | 1400 / 11200 |
| Plain | 2903 | 552 | 32/31/26 | 15/16/4 | 2313 | 2/3/14 | 9 | 1356 / 10744 |
| Stable | 2901 | 573 | 31/32/32 | 31/30/22 | 2613 | 2/2/6 | 0 | 1497 / 11968 |
| Stable | 2902 | 576 | 32/32/32 | 25/21/10 | 2536 | 0/2/8 | 2 | 1522 / 12176 |
| Stable | 2903 | 576 | 32/32/32 | 20/21/15 | 2557 | 4/4/5 | 12 | 1527 / 12192 |

Disconnected attempts scan zero rows. Stable 2901 failed revision on invalid
operations. Plain 2902 and 2903 made invalid moves and fell short on delay 3
efficiency and switch/gap witnesses. Plain 2903 also submitted rejected answers.

Memory failures per condition, out of 384 episodes per column:

| Fit | Offline complete | Online complete | Offline gap | Clean | Absent | Swapped | Spoof |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain 2901 | 29 | 9 | 6 | 10 | 9 | 9 | 9 |
| Plain 2902 | 82 | 21 | 64 | 46 | 46 | 46 | 46 |
| Plain 2903 | 74 | 14 | 60 | 56 | 56 | 59 | 56 |
| Stable 2901 | 14 | 10 | 9 | 12 | 10 | 10 | 10 |
| Stable 2902 | 63 | 9 | 48 | 8 | 8 | 8 | 8 |
| Stable 2903 | 41 | 21 | 37 | 8 | 8 | 8 | 8 |

The selective script solved every memory episode. All four weaker controls
completed zero whole groups. Always reading on gaps solved 2304 episodes,
never reading 1152, erasing connectivity 924–1118 and resetting at the fork
405–516. On revision the script scored 576, fixed-left 480 and resetting
after return 211–372 efficient successes. Independent CPU replay on RO02
checked 8,064 revision and 96,768 memory traces, including controls.

All 204 sampled runs produced ordered visuals for every operation, including
mistakes. The 2,049 tiles matched their latent digests. Text-loop totals
for 34 cases per fit were 293, 302, 317 ms for plain and 337, 286, 269 ms
for stable in seed order. These descriptive times exclude draining the
renderer. Stream integrity does not imply a correct answer.

The error counts alone cannot attribute a failure to joint training or
reply verification. Next locate the earliest divergence on unsupported
answers and test whether correcting the early route changes later behavior.

## Reproduction

Use fresh output directories on the same GPU backend.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- .venv/bin/python -m experiments.joint_fit --out .data/j406/first
orch-res run gpu -- .venv/bin/python -m experiments.joint_eval --root .data/j406/first --out .data/j406/eval --held-out
```
