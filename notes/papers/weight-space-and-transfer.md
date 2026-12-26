# Writing a decision and translating its inputs

Read 26 December 2026. Scope covers the reported experiments below. Neither
source establishes that an autonomous recurrent controller can be transplanted.

## Direct construction

[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)
is a research post. The small policy examples and the 9×9 Go experiment
distinguish writing a tensor program from improving it after observing play.
The Go harness masks invalid actions. A feedback unit can include many games.
Counting only author calls would hide both costs. The reported network has
1,480,274 weights, but the author expresses repeated spatial logic in code.
Parameter count alone says little about the complexity of that program.

For Gate B, publish the observation contract and record any action mask.
Report builder size, forward evaluations, author feedback, update budget and
tied weights. Freeze the first builder before any episode. Any revision after
seeing behavior belongs in a separate arm with new evaluation worlds.

## State translation

[Plato’s Key v1](https://arxiv.org/html/2612.33762v1), sections 3, 4.1–4.2
and 5, with the layer selection and map comparisons in the appendix. The
authors align contextual states from paired prompts and select layers on a
validation set. Patching the recipient tests whether it acts on the mapped
entity. In the main comparison both models already answer the facts. Raw
cross-model accuracy was 40.3%, against 56.5% within models. Median retention
over pairs is a separate statistic. The 256-component result retains 88.6%
of full-rank accuracy. It does not imply a 256-dimensional controller.

Composing maps tests coordinate transfer. It does not require the recipient
to plan multiple steps. A high geometry score can also select a poor layer
for functional transfer. See the [earlier JEPA reading](platonic-jepa.md).

## Decision for the connector

After a controller works, freeze it. First rotate its observations with a
known inverse. Then compare a fitted alignment, shuffled anchors, unaligned
states and a matched adapter. Split by entity before fitting and reserve
unseen action compositions. Log entity recovery, first action divergence
and paired task success separately. If identity transfers but decisions
do not, test changes in state induced by evidence on matched prompts before
adding capacity. Keep teacher runs offline and gradients outside the core.
