# Knot capability reports

[30 December 2026](2026-12-30.md) · [29 December 2026](2026-12-29.md) · [First report, 28 December 2026](2026-12-28.md) · [Run the flagship](../../README.md#try-the-flagship)

Compare the previous 24 hours with the last verified checkpoint. Name the
checkpoint, digest, training budget, test split, and simple control. Report
what changed in weights, what decisions Python still makes, what transfers,
what a reader can run, and which direction should stop. A day without a
demonstrated gain is a valid result.

## One checkpoint per column

Run the following checks on identical frozen weights across conditions.
Keep separate columns for the flagship and each challenger. Never combine
the best seeds from separate tests. Mark missing interfaces or artifacts
as untested. Keep original gates and failures visible.

- Check navigation, saving, return, branch choice and termination with no teacher.
- Replay retrieval disconnected, connected, missing, misleading and conflicting.
  Count unsupported answers, abstentions, extra reads and timeouts.
- Vary goal timing and corrections. Record the first branch and eventual outcome.
- Check every text segment has an ordered latent visual and measure text latency.
- Repeat on an unfamiliar task with the same core. Document any translation,
  demonstration, candidate generation or search performed by the harness.

Record active and stored parameters, recurrent state, external storage and
runtime requirements. Report decisions per episode and measured warm latency
with hardware and batch size. Separate compilation and rendering. Leave
unmeasured entries open. Require preserved capabilities and safety before
promotion. A new task family is required for a claim of transfer.
