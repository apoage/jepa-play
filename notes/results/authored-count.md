# Counting in the seven-action cell

**Authored control passed on 4,064/4,064 decisions.** A single set of FP32 weights can accumulate evidence and use a later price to decide between READ and ABSTAIN. This establishes finite representational capacity. It says nothing about recovering these weights from examples or keeping prior skills. This control replaces the entire parameter set.

## Frozen protocol

J521 specified all binary strings of lengths 2 through 8 crossed with the eight odd sixteenths as prices. No sampling or training. Exclude mathematical ties (none occur). Require a strictly positive target margin over all six alternatives in every case. The optimal action buys a uniform draw exactly when the fraction of positive tokens exceeds the price. A Python counter and comparison solve this exactly.

Python forces the prefix and supplies a final price frame. Only the final decision counts. The ordinary aligned policy step sees a signed token in slot 66 or the price in 67. It receives no length, count, labels or action mask. The authored biases suppress the five unrelated actions.

## Mechanism and limits

One state coordinate approximates a positive count with a small update gate. A second tracks elapsed tokens. Nine steep threshold gates use this length signal to copy the price into approximately one coordinate per token. The READ logit approximates positive count minus length times price. ABSTAIN has logit zero. Length thresholds are hand-engineered, with no claim beyond the finite test. High gains and small updates warrant a separate precision test.

| Length | Correct / total | Minimum target margin |
|---|---:|---:|
| 2 | 32/32 | 0.12495 |
| 3 | 64/64 | 0.06250 |
| 4 | 128/128 | 0.24951 |
| 5 | 256/256 | 0.06250 |
| 6 | 512/512 | 0.12410 |
| 7 | 1024/1024 | 0.06194 |
| 8 | 2048/2048 | 0.49741 |

Reproduce on CPU with `JAX_PLATFORMS=cpu .venv/bin/python -m experiments.count_audit`. See [history bounds](history-bounds.md) for the simpler four-token decision. These experiments share an interface and have different test sets.
