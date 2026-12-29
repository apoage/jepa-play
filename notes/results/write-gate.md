# Round 151 · Can six learned values preserve a bookmark?

**Rejected.** A recurrent register learned to favor SAVE almost completely. Residual changes from later commands still moved every stored vector outside the required radius. The policy abstained on every request. It was no more useful than always abstaining.

## Where the error comes from

The [recurrence](../../experiments/write_gate.py) has six FP32 logits and a 32-coordinate register initialized to zero. At each supplied action it replaces a fraction of the register with the observed vector. That fraction is the sigmoid of the corresponding logit. Only three commands occurred. No command was labeled as a write. The target was the raw observation after a simulated RETURN. The convex update, zero state, command menu, when to save, and final distance rule are supplied. This is supervised outcome prediction.

Fit 11 learned logits of 5.557 for SAVE, −5.091 for INSPECT_0 and −5.545 for INSPECT_1. Each subsequent inspection still writes about 0.4% to 0.6% of its observation. An explicit register that copies the most recent SAVE without mixing passed every required panel.

| Frozen panel | Largest measured error | Largest ideal upper bound | Supported requests missed by all fits combined |
|---|---:|---:|---:|
| Historical single | 0.0456 | 0.0838 | 2,304 |
| Historical overwrite | 0.0360 | 0.0682 | 1,152 |
| Fresh single | 0.0504 | 0.0838 | 2,304 |
| Fresh overwrite | 0.0378 | 0.0682 | 1,152 |
| Historical exact names | 0.0523 | 0.0838 | 828 |

The [analytical diagnostic](../../experiments/write_certificate.py) bounds error by the missing coefficient on the latest SAVE plus the sum of coefficients on other observations, scaled by the maximum input norm. It uses ideal arithmetic. The FP32 checks measure consistency with tolerance 0.000002 and provide no rounding guarantee. A loose upper bound alone cannot establish failure. Executed decisions establish it here.

## Protocol

Train on 256 worlds from 751000 with delays 1 and 2. Compare intact commands, erased actions, and commands shuffled across examples at valid positions. All start at zero and use Adam 0.03, batches of 128, 1,500 updates, fit seeds 11–13 and development world 11. Accept iff Euclidean distance is at most 0.01. Keep that radius fixed despite the development failure.

For each fit and delay 1–3 require all 64 groups for both historical 758500–758563 and fresh 764500–764563 single-save and overwrite histories. Require all 23 historical Glimmer pairs on the exact view. Require zero false returns, zero misses and a lead of 20 synthetic or seven name groups over each sham. All five panels must pass. Alternate spelling was exploratory and missed all 828 supported queries too. The external bank has 46 identities from [round 150](bookmark-transfer.md). The earlier [forecast policy](return-choice.md) used different objectives and readouts, so comparisons are historical.

Run the first command under the GPU lease. Use the same frozen files for the CPU evaluation.

```bash
.venv/bin/python -m experiments.write_run "$GATES"
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.write_run "$SCORES" --evaluate "$GATES" --views "$VIEWS"
```

The next design should give the model a reason to choose when to save. Keep the final comparison explicit so the write decision can be tested independently.
