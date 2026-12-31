# 11 · Can we write the first knot directly into weights?

Owner's proposal, 26 December 2026, in the owner's own words: "i can take sota llm like you astra or other
to wirite core directly" and "write it down as idea 11". The experiments, gates and precision notes
below are agent-written. A possible starting point for
[the knot and its universal neural connector](09-the-knot.md). The [65-slot development replay](../notes/results/authored-rule.md) is a precursor.
See the [reading note](../notes/papers/weight-space-and-transfer.md).

**Status after the proposal.** The [frozen construction](../notes/results/controller-freeze.md)
passed the [J263 pilot](../notes/results/blind-control.md) with 15,694 FP32
entries. A script tied the authored circuit. The [calibrated bias edit](../notes/results/bias-rollout.md)
later helped delayed choices but missed its retention gate. The original
proposal below describes the hypotheses. See the [research audit](../notes/research-history.md#thirty-round-trajectory-audit)
for the current decision.

**Give a frontier LLM the job of writing the first working recurrent core.**
Start with roughly 16,000 FP32 parameters. Let the author specify individual weights
or write a short program that builds the matrices. Remove the author and the builder.
What can the resulting network do on its own, before a single gradient update?

The appeal is a head start. We might be able to write the machinery for preserving
a thought, trying an action, noticing a gap and returning to an earlier question.
Then predictive training can discover better ways to use that machinery at the same
parameter count. Leave room for routes and interactions the author never anticipated.

## Two complementary clues

[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)
reports direct authorship of small game policies and procedural construction of a
1,480,274-weight Go policy. In the latter experiment a program filled tensors from
zero. The strongest comparison allowed feedback from play. Keep one-shot construction,
feedback-assisted editing and gradient training separate in our accounting.

[Plato’s Key, v1, sections 4.1–4.2 and 5](https://arxiv.org/html/2612.33762v1)
studies how to translate an entity's contextual hidden state between language models.
On the main test both models already knew the relevant facts. Patching the translated
state produced the intended answer in 40.3% of cases across models versus 56.5%
within models. A 256-dimensional projection retained 88.6% of full-rank transfer
accuracy. Their multi-hop experiment chains translation maps. The factual questions
themselves take one hop.

Together these suggest a division of labor. **Write an operation once. Learn a small
change of coordinates for each source of representations.** The open question is
whether an operation still works after translation. A connector might preserve which
entity we mean while losing which action to take or what changed.

## First experiment · a core with no training

Give the author a fixed recurrent architecture, tensor shapes, observation format,
legal actions and task rules. Use JAX. Allow a deterministic tensor builder with no
examples, fitting, rollouts or scoring. Freeze and hash its output before generating
test worlds. Run only the agreed forward equations at inference. The harness supplies
observations and executes requested actions. It cannot pick the next operation, inspect
the answer for the core or implement a hidden graph traversal.

Start with two possible routes to a goal. One branch can lead to a dead end. The
core can inspect an edge, preserve a branch point, return, take another route, answer
or report insufficient evidence. Include cases solvable immediately, cases requiring
a return and cases with an indispensable edge missing. Randomize entity vectors,
branch order and the location of the dead end. Pair worlds that differ by one
consequential edge. Check that the decision changes when the evidence changes.

Proposed pilot gate, to freeze in a brief before scoring. Use seeds 1101–1103,
256 pairs per case type per seed, a 16-action budget and a unique reachable goal
when evidence is complete. Require at least 90% correct on both members of a pair
in each stratum per seed, including correct abstention. Require a 20 percentage
point advantage over a fixed first-branch policy on return cases. Report a scripted
backtracking solver as a reference and replay the action traces. A pass establishes
that a designed circuit can execute this procedure. Emergence needs separate evidence.

Run random and standard structured initializations through the same harness. Then
train copies of all three starts with identical JEPA data and update budgets. Compare
learning speed, retention and transfer to deeper paths and unfamiliar action sets.
Record author calls, feedback, builder size, parameter sharing and inference cost.
A 250M tensor built by repeating one small block may still contain only one idea.

## Second experiment · can we plug the same operation into another model?

Freeze the working core. Start with a known rotation of the input space and its
exact inverse as a sanity check. Then fit a Procrustes map on paired offline
activations from two frozen teachers. Split by entity before fitting and reserve
unseen compositions. Keep the teachers off during evaluation. Compare unaligned
inputs, shuffled anchor pairs, the fitted map and a learned adapter of equal budget.

Measure entity recovery and correct downstream action separately. If the connector
recovers the right name but the core follows the wrong branch, we have localized a
failure that a retrieval score would hide. Eventually try a specialist with a genuinely
different representation, such as a geometry model. Keep adapter gradients out of
the core.

## Precision is part of the design

Keep FP32 as the reference. A tiny change can flip a close gate and send every
subsequent step down another path. Replay identical worlds with rounded weights
and FP32 state, then lower state precision separately. Log the first divergent action,
the gap between the top two action scores, final success and error versus horizon.

If rounding breaks the circuit, try writing a lower-precision version directly.
Widen decision margins, rescale internal coordinates or retain selected gates in FP32.
Compare the resulting behavior and total bytes, including conversion tables. Whether
the compact core needs every bit is an empirical question.
