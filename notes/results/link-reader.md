# A 4,403-value reader trained on single links follows a chain

A frozen policy chose a sequence of three FOLLOW actions and an ANSWER on 983 to 998 of 1,024 unseen complete four-link problems per fit. Returning the initial query at every step reduced that to zero. A missing final link exposed a serious failure. **All 408 unsupported answers across the three predictive fits occurred when the required key was absent.**

| Predictive fit | Complete four-link / 1,024 | Missing, all depths / 3,072 | Conflict, all depths / 3,072 | Unsupported | Timeout | Literal groups short / long, each of 64 |
|---|---:|---:|---:|---:|---:|---:|
| 11 | 998 | 2,760 | 3,055 | 142 | 70 | 64 / 64 |
| 12 | 983 | 2,746 | 3,062 | 155 | 66 | 63 / 61 |
| 13 | 986 | 2,792 | 3,054 | 111 | 60 | 64 / 64 |

Runs share worlds across fits. The literal groups use the [donor task](dense-cues.md) as structured records. Python parses the table and hashes each label independently into a unit vector. The hashes encode identity alone. The student receives every row and chooses among them. The donors read text and the evaluator compared two possible completions. Their accuracies are not directly comparable.

## Attribution and controls

The online encoder maps 32 input coordinates through a 64-wide GELU layer to a normalized 32-dimensional state. A learned diagonal metric ranks the keys. A learned policy sees the two highest scores and attention-weighted terminal flag. It selects FOLLOW, ANSWER or ABSTAIN. Code supplies row storage, a type bit, the hard pointer, feedback of the selected value and a six-step cap. There is no trained recurrent gate beyond the policy. Without the feedback, every tick sees the same problem, so a failed chain under that control is expected. Exact matching with the same type information solves every case.

All four training arms use local action labels and the same encoder regularizer. The predictive arm also minimizes next-representation error using a soft selection of encoded values for FOLLOW or ANSWER and the query for ABSTAIN. The stopped encoder uses an exponential moving average of 0.99. Weights include 4,256 online encoder entries, 32 metric entries and 115 policy entries. The target copy adds 4,256 training-only values. Stored loss histories and diagnostics are separate. No donor or external store is connected during training or inference.

| Exact generated trajectories / 9,216 | Fit 11 | Fit 12 | Fit 13 |
|---|---:|---:|---:|
| Predictive | 8,801 | 8,784 | 8,818 |
| Explicit row labels | 8,353 | 8,589 | 8,393 |
| Action labels alone | 8,531 | 8,647 | 8,395 |
| Shuffled prediction targets | 5,887 | 6,570 | 6,387 |

The predictive arm failed the required five-point gain over both supervised comparisons. It passed only 12, 11 and 10 of 36 reliability cells. Each cell requires at least 99% exact trajectories with zero timeouts and unsupported answers. Each fit passed the 90% complete-group gate on both literal splits and the four-hop margin over cut feedback. Encoder participation ratios exceeded eight. The observed composition is evidence of reusable control within this representation. It gives no evidence yet of teacher transfer or natural-language understanding.

## Replay

Run each command with the existing environment. Training and panel evaluation require one leased GPU each. Use FP32 highest matmul precision. The last command builds a standalone page from recorded runs in a new file.

```bash
python -m experiments.link_reader ROOT
python -m experiments.link_panel ROOT
JAX_PLATFORMS=cpu python -m demos.link_reader ROOT reader.html
```

Training uses 2,048 six-record tables, seed 972001, equiprobable local outcomes, 1,500 Adam steps at 0.003, batch 64, seeds 11 to 13, SIGReg weight 0.1 and 32 directions. For N in 6 and 14, seed 972100 + N, evaluate 256 Gaussian and 256 sign-vector worlds per cell at depths one, two and four. Match intact chains with absent and duplicate final keys. The target is the exact action path including the selected row for every FOLLOW and ANSWER. ABSTAIN uses no selected row. An answer on a failed path counts as unsupported. Short and long literal panels reuse seeds 944002 and 944003. Fit 11 drives the replay. The first example and first missing-link unsupported answer on the fourteen-row Gaussian panel illustrate behavior, with no role in scoring.

A NumPy recount matched all recorded scores. A separate FP32 reconstruction first disagreed on equal-key tie breaking. Some identical inputs in different array positions received slightly different projections. Uniform FP64 accumulation reproduced every recorded action and row choice across all 15 initial and trained checkpoints. The original FP32 scores stand.
