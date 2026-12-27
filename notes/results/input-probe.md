# A 48-weight update collides with action feedback

**Rejected.** All six controllers fit the 12 training decisions exactly. None passed all held prices. On both devices the first old trajectory changed at the warmup check. The premise that slots 66 and 67 were free was wrong. The raw memory encoding reserves them, then the live [feedback adapter](../../experiments/feedback_batch.py) populates them with the previous inspection. This invalidates an inference about unavoidable forgetting.

## Protocol frozen before scoring

Start from each machine's three J500 opposite-first fits. Update only the 24 free rows of the first layer in columns 66 and 67. Use 1,000 full-batch Adam steps at 0.03, FP32 highest, final seven-way cross entropy, no shuffle. Python forces four signed evidence frames followed by a price, supplies supervised READ or ABSTAIN labels and scores only the last step. All seven logits compete. See [history bounds](history-bounds.md) for split definitions and the simple count solution. The held prices preserve the low/high category.

Require every fit to solve every decision with strictly positive target margins, no illegal choices, and beat both unchanged and state-reset controls on held prices. Also require exact J511 action sequences and tile digests on 720 legacy episodes per device. The reset restores h0 immediately before price.

| Device and seed | Unseen orders /16 | Held prices /28 | Illegal on held prices | Reset correct /28 |
|---|---:|---:|---:|---:|
| RTX 2901 | 16 | 27 | 1 | 4 |
| RTX 2902 | 13 | 26 | 0 | 10 |
| RTX 2903 | 12 | 26 | 1 | 14 |
| CMP 2901 | 9 | 19 | 4 | 14 |
| CMP 2902 | 12 | 25 | 0 | 10 |
| CMP 2903 | 13 | 25 | 1 | 14 |

Unmodified policies made illegal choices throughout the new probe. One additional illegal unseen-order action occurred on CMP 2901. The updates improve the controlled decision, with substantial variation between fits. The two devices started from separate checkpoints.

Run `python -m experiments.input_probe --fit FIT --archive ARCHIVE --out OUT` on each matching J500 GPU setup under lease. Expect the retention assertion to exit nonzero after writing checkpoints and scores. No legacy episodes were logged and no tile parity is claimed. Both sets of checkpoints and score files returned. The remote failure preceded its backup and checksum step. Local inspection verified the allowed update region and recomputed counts from logits. Keep J500 intact. Test isolated input columns with the same learned values before any more training.
