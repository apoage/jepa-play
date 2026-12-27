# Does an activation transfer an operation or carry the answer?

27 December 2026 · J562 reading and independent checks of the primary reports. Extends [the extraction review](knot-extraction.md). Neither experiment was replicated here.

## What the interventions establish

[Auditing Answer Containment v3](https://arxiv.org/html/2606.03280v3), sections 2–4 and appendix A, audits archived generations from a Pythia-160M sender and frozen Pythia-410M recipient. Their width-changing affine map alone uses 787,456 parameters. Restoring the recipient’s native states reproduced all 396 baseline outputs. Replacing states across prompt positions reduced word-boundary answer containment from 35/396 (8.84%) to a three-seed mean of 0.25%. Norm matching reached 0.76%. Containment includes incidental mentions. Exact match was zero throughout.

The more informative control pairs prompts by length. On 383 prompts across three seeds, paired, shuffled and random replacements scored 8, 6 and 0 hits respectively in 1,149 evaluations each. The 90% interval for paired minus shuffled spans −0.43 to +0.78 percentage points. Prompt identity remains unresolved. A decoding rule also blocked a three-token sequence in 148 answers. The drop persisted on the remaining 248 prompts. This single model pair and intervention cannot rule out other ways to exchange states.

[Convergence Without Understanding v1](https://arxiv.org/html/2605.23315v1), sections 2–3, reports that representation similarity measured by centered kernel alignment was higher on collectively difficult items than easy ones (0.897 versus 0.830). The authors report 66% transfer accuracy for a correctness probe, with 1.5% to 5.5% prediction flips under ablation. A within-model ablation tests a different question from cross-model substitution. Neither probe accuracy nor shared geometry tells us that replacing a state preserves a useful action.

## Implications for the Knot

The local MiniLM proxy failed the [inverse similarity test](../results/inverse-meaning.md). Its pooled readout cannot serve as a successful donor for that behavior. This leaves other operations and intermediate representations open. MiniLM, Muse Glimmer and EmbeddingGemma 2 are distinct.

Before attributing reuse to an extracted operation, require a donor that solves paired counterfactuals and an unchanged recipient that reproduces its own outputs through the intervention hook. Hold out entity names, subwords and answer identities. Transfer across worlds in which the same operation yields different answers. Check whether a probe can predict the recipient answer from the donor update alone. Failure to decode is insufficient proof of independence.

Compare identity, norm-matched random, constant mean, length-matched shuffled and authored updates. Never fall back to the original donor when a shuffle is impossible. Report excluded cases. Charge alignment data, the adapter and any new task supervision separately. Score paired decisions and unsupported answers directly. A successful teacher intervention still needs a standalone closed-loop test with teacher and memory disconnected.
