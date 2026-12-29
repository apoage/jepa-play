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
