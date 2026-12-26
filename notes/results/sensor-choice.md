# J345–347 · Choosing a sensor from sampled outcomes

**The one-decision test passed.** All three recurrent fits trained on
observed outcomes selected the correct sensor on all 1,536 fresh cases
each. They also succeeded with three distractors after seeing only one
or two in training. Each training example supplied the consequence of a
single random action. There were no expert action labels.

Resetting the recurrent state just before acting reduced each fit to
50% accuracy. Shuffling the outcomes within actions yielded at most two
complete groups of 128 at any delay. The model uses earlier information
to predict which inspection will return a packet. A one-comparison
script ties it. Learning to decide when to investigate remains open.

## Fresh choices

Each triple gives complete groups out of 128 for one, two and three
distractors respectively. The final column is the highest Brier error
across those delays for the observed fit.

| Fit | Observed | Shuffled | Reset | Worst Brier |
| --- | --- | --- | --- | ---: |
| 2501 | 128 / 128 / 128 | 0 / 0 / 0 | 0 / 0 / 0 | 0.00000190 |
| 2502 | 128 / 128 / 128 | 1 / 0 / 0 | 0 / 0 / 0 | 0.00000127 |
| 2503 | 128 / 128 / 128 | 2 / 2 / 2 | 0 / 0 / 0 | 0.00000137 |

The reference script passed all groups. Fixed left passed none and
solved 256 of 512 individual cases per delay. No policy chose an
operation outside the two inspections. All fits share the same fresh
worlds. The 4,608 correct choices count repeated tests of 1,536 cases.

Of 4,096 random training interventions, 577 inspected left and 567
inspected right. They received 284 and 292 packets respectively. The
other 2,952 operations received no packets. Both arms had identical
frames, lengths, sampled actions and packet totals per action. The
control breaks the link between context and response while preserving
how often each action works.

The next test should make the first sensor choice change which evidence
is available for another choice. Require the same recurrent state to
support both decisions. A fresh state between decisions is a control.

## What the model chooses

The [world](../../experiments/sensor_world.py) assigns two random
32-dimensional unit vectors to left and right sensors. The first frame
contains the left label and a request. One to three unrelated vectors
follow. The request remains visible. A fixed final marker signals when
to act. Both sensor orders and both possible requests occur for every
world. For a fixed request, changing the order changes the correct action
and leaves all frames after the first identical.

One unmasked decision selects from seven operations. Only inspecting
the sensor with the requested label delivers a packet. The other sensor
and the five remaining actions produce silence. A script needs just one
equality comparison and the knowledge that the labels are complementary.

The [training runner](../../experiments/sensor_fit.py) samples one
uniform random action per case and predicts the presence of a packet
for that action alone. Only its final valid logit gets a binary
cross-entropy target. No demonstration supplies the desired action.
The control shuffles packet bits within each action, preserving the
response rate of each operation. We fix the preference for receiving
a packet by choosing the largest predicted logit. Here the packet
itself tells us whether an inspection was useful. This is a strong
task-specific signal.

The harness supplies the request, observation order, decision time
and action semantics. The core retains information over the delay and
selects one action if it succeeds. This test cannot establish learned
stopping, a search strategy or a general latent world model.

## Protocol

Both arms start from the same aligned controller for each fit seed
2501–2503. It has 15,727 FP32 entries, including 7,104 frozen entries
that expose signed coordinate differences. Adam uses 0.003, batch 64
and 16 matched epochs of 4,096 cases for 1,024 updates. Initial state
entries are clipped to [−1, 1]. Training crosses seeds 345000–345511
with one or two distractors, two orders and two requests. Action sampling
uses seed 345 and shuffling uses seed 346.

[Evaluation](../../experiments/sensor_eval.py) crosses 128 new seeds
345800–345927 with delays 1, 2 and 3. Delay 3 is longer than training.
Each of 11 policies makes 1,536 decisions. At decision time each neural
policy scores seven actions and executes one. Earlier frame outputs
are discarded. The diagnostic Brier score averages squared probability
errors for both inspections after action selection. The simulator
supplies both outcomes for this diagnostic only.

Every observed fit at every delay must solve at least 116/128 groups
with all four choices correct, beat both its shuffled counterpart and
its state reset by at least 26 groups, and score at most 0.10 Brier
error. The reset restores the initial state immediately before the final
frame. The script must solve every group. Reset and fixed left must
solve none. The same seeds recur across comparisons.

## Reproduction

Use an unused output path and the same CUDA backend in both phases.
Read the gate in the evaluation summary separately from process exit.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.sensor_fit fit .data/j345/first
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.sensor_eval .data/j345/first
```

The separate RO02 replay checked all 16,896 records. It reconstructed
packet outcomes from the order and request, checked action consistency
with the recorded probabilities, and recomputed group counts, Brier
scores and the gate. It did not rerun inference.
