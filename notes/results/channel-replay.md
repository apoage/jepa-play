# Round 93 · Separating evidence from inspection feedback

**Both behaviors survived in each of six frozen controllers.** Moving the 48 learned input entries to a disjoint pair of channels restored the prior replay and preserved the new probe scores exactly. This also preserved the [probe failures](input-probe.md).

| Device | Old episodes matched | Old segments matched | New actions matched | Max absolute logit change on probe |
|---|---:|---:|---:|---:|
| RTX 3090 | 720/720 | 6,392/6,392 | 168/168 | 0 |
| CMP 170HX | 720/720 | 6,390/6,390 | 168/168 | 0 |

## Fixed intervention and criterion

Start each device from its own J500 fits 2901–2903. Restore all original weights except w1 rows 64 through 87 in columns 68 and 69. Copy those two columns from the matching J519 tuned columns 66 and 67. Move the four-token evidence and price frames accordingly. The [live adapter](../../experiments/feedback_batch.py) still writes previous inspections into 66 and 67. Check that the legacy inputs at 68 and 69 are zero after feedback encoding. No retraining or extra parameters.

Require every [J511 replay](stream-replay.md) action and tile digest to match and every new decision to match the corresponding J519 tuned choice. Compare all seven probe logits for each of the 12 training, 16 unseen-order and 28 held-price cases per fit. Timing is excluded. The original J519 overwrite failed on the first old trajectory on both devices.

## Interpretation

Python assigns the input channels. With unused inputs zero, changing their weights cannot affect the legacy preactivation. The new probe uses only the moved channels. This is a wiring repair that preserves two behaviors in the same parameter set. The cell has yet to select the channel itself or decide how much evidence to collect. The probe still forces four observations. Mixed simultaneous inputs and general retention outside this sample remain untested.

Run on the matching GPU under lease, FP32 highest, with J500 fit and archive, J519 probe directory and J511 baseline trace.

```bash
.venv/bin/python -m experiments.channel_replay --fit FIT --archive ARCHIVE --probe PROBE --baseline_trace TRACE --out CHECK
```
