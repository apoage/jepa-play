# Teacher competence before operation transfer

The [paired evidence harness](../../experiments/donor_check.py) is a test
fixture. No LLM has passed it. The public controller and both inspection
challengers have received no operation from a generative teacher.

The first draft let every key agree or disagree together. A model could
ignore the query. The corrected generator requires opposite answers for
two queries over the same evidence. Each counterfactual pair shares a word
multiset and query. Only one source swaps the two signs. Separate templates,
terms, orders and distractor depths challenge lexical matching.

1. Pin an offline generative runtime and verify source, licence, checkpoint
   digest, native tokenizer and numerical replay. Calibration seed 804000,
   evaluation seed 804500. Test actual lexical token IDs without special
   tokens. The regex check is only a fixture. Block scoring on overlap.
2. Require at least 90% complete pairs in every stratum and at least 20
   percentage points over fixed and cue-only controls. The harness field
   `gate_pass` covers the fixed controls only. Check cue-only separately.
   Randomize presentation and expose only individual prompts to the donor.
3. Before distillation require native replay through the intervention hook
   within 1e-5 at FP32 highest, exact repeatability, and an answer-containment
   probe. A direct answer copy would be label transfer.
4. Only then compare student-only, matched random, shuffled, authored and
   donor-derived operations. Hold student parameters, splits, updates and
   examples fixed. Evaluate teacher-free action choice, unfamiliar
   combinations, unsupported answers, stability and retention.

The [Glimmer export](../extraction-feasibility.md) contains static rows. The
model file exists on RO02, but no compatible pinned local inference and
capture runtime was verified in this window. [MiniLM capture](layer-capture.md)
is an independent encoder proxy. Do not treat either as evidence that an
operation transferred. The [wider predictive donor](predictive-distillation.md)
also failed to improve the earlier matched comparison.

## Size, compression and operation isolation

The 29 December header inventory found Qwen3 0.6B and 8B BF16 plus a mixed
8B FP8 export. All three tokenizer.json digests matched. The 8B generation
settings differed. These metadata checks establish neither donor competence
nor common checkpoint ancestry. The small copy lacks local licence metadata.
Verify provenance and permissions before loading. No weights were read in
the inventory.

- Compare size within the dense BF16 family. Depth, width and training history
  can also change. Do not infer a causal effect of parameter count alone.
- Compare precision only with verified common weights and identical token IDs,
  decoding, prompts and interventions. Otherwise label the export comparison
  exploratory. Do not treat AWQ versus FP8 as an isolated precision test.
- No matched older/newer or distilled/undistilled pair has been established.
  Keep architecture, era and distillation as separate open questions.

Use only development pairs to select layer, site and rank from 1, 2 and 4.
Report all ranks against controls of equal rank and matched intervention norm.
A larger model can have higher task accuracy without a more isolatable operation.
Test causal swaps on novel bindings against identity, mean, random, shuffled
and wrong-pair updates. Reverse recipient answer polarity to expose direct
answer copying. Freeze the intervention and retention criteria before evaluation.

Report donor competence, causal extractability and standalone student gains
separately. The decisive result is better unseen composition accuracy or fewer
examples to reach the same target at fixed Knot size and retained reliability.
