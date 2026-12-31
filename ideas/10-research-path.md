# 10 · From following actions to choosing them

## Thesis

**The model owns the computational trajectory.** A compact recurrent core should predict what its actions will change, investigate gaps in the evidence and decide when to answer or abstain. A teacher can help it learn offline. The same frozen core should work without the teacher and retain useful behavior with external memory disconnected.

The thesis sentence was drafted by an agent. The owner sent it on 26, 28 and 30 December 2026 and asked to emphasise it. The owner's own words for the same aim: "aim the smart thinking core capable of retriveal and expression" (25 December 2026) and an inner world that "can comunicate reason retriveal and express" (26 December 2026). The whole line, from the inner-world core to extraction, is in [the spine](00-spine.md).

## What we know

- [Successor prediction](../notes/results/rounds-196-217.md#round-213) improved long routes on a supplied graph. The harness gave the goal rule and supervised actions. The test leaves open whether the model weighs alternative futures before choosing.
- [Register-v0](../demos/register-v0.md) reused learned predictions after an edit. Raw targets tied. A [written question rule](../notes/results/rounds-196-217.md#j1711) used those predictions to ask for evidence, then failed when the reply was secretly substituted.
- [Extra time](../notes/results/rounds-196-217.md#round-199) helped a reader reach a late link. [Matched comparisons](../notes/results/rounds-196-217.md#round-215) have yet to establish that time reliably replaces width.
- The [flagship](../README.md#try-the-flagship) and these challengers have separate weights. No single checkpoint has demonstrated the whole procedure.

## Open goalposts

The [research tree](../research-tree.md) owns the questions and prerequisites.

- **A4b** · Learn when to ask. Compare learning from predicted consequences with scripted labels, including misleading and missing replies.
- **D3** · Establish a donor that solves a multi-step task over several generated tokens before trying to extract its procedure.
- **F1** · Recognize when an agent is stuck while distinguishing legitimate waits.
- **G5–G7** · The spine's open questions: a mouth reading a trained core's own vector, chaining facts, the toddler loop.

## What would change our mind

Prefer the simpler mechanism when it matches the learned one under the same evidence and cost. A predictive controller earns credit when removing or scrambling its predictions breaks the decision, direct controls fall behind and the gain survives a change of environment. A donor procedure earns credit when a standalone student improves over matched controls. A watcher earns trust by recognizing both real stalls and legitimate waits.

## Research governance

Follow [AGENTS.md](../AGENTS.md). Name the capability, uncertainty, decision, host contribution, simplest alternative, transfer setting, flagship path and independent work. Freeze controls, seeds, budgets, leakage checks and failure criteria before scoring. Preserve failures and distinguish authored behavior from learning.

[Historical audits through round 195](../notes/research-history.md) · [The knot](09-the-knot.md) · [Weight-space programming](11-weight-space-programming.md)
