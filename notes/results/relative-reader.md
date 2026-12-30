# Round 193 · Measuring how close a record is to a self-match

Changing the similarity function at the same **4,403 parameters** reduced unsupported answers from 405 to 20 across three predictive fits on the same fresh problems. Every unsupported answer and timeout from these fits occurred when a needed key was missing. The safety requirement remains unmet.

| Fit | Four links before / after, out of 1,024 | Unsupported before / after | Timeouts before / after | Cells passing before / after, out of 36 |
|---|---:|---:|---:|---:|
| 11 | 989 / 1,020 | 144 / 5 | 69 / 2 | 8 / 29 |
| 12 | 978 / 1,013 | 152 / 11 | 81 / 8 | 9 / 22 |
| 13 | 979 / 1,015 | 109 / 4 | 70 / 2 | 8 / 27 |

Each fit uses the same 9,216 generated runs including 3,072 missing keys. Counts across fits reuse worlds. Both size conditions and both code distributions share the original one-step training protocol. Only the diagonal score and its reference point changed. Rescale both arguments by the exponential of the learned diagonal, normalize each, then multiply cosine similarity by the square root of 32. Subtract the ideal self-score from the two leading scores before policy classification. This supplies a strong prior about exact matches. Code still supplies the feedback and terminal type described in the [original reader](link-reader.md). The online model chooses which record to use and whether to follow, answer or decline.

| Local action supervision plus | Correct out of 9,216 for fits 11, 12, 13 | Unsupported across fits |
|---|---:|---:|
| Latent prediction | 9,190 / 9,142 / 9,170 | 20 |
| Correct row labels | 9,207 / 9,200 / 9,190 | 4 |
| No auxiliary prediction | 9,206 / 9,203 / 9,197 | 8 |
| Shuffled targets | 9,117 / 9,116 / 9,080 | 14 |

Each predictive fit cleared the 75% reduction requirement and retained or improved both literal splits and four-link success. All three reached 64/64 literal groups on each split. Even two random initializations reached 64/64 on those splits by answering almost everything. Each produced 8,192 unsupported answers on the generated panel. Cutting feedback gave zero complete four-link successes per trained predictive fit. Exact matching solves every case. Encoder participation ratios were 17.45 to 17.72. No predictive fit met the original 99% per-cell reliability gate with zero timeouts and unsupported answers or the five-point advantage over both supervised comparisons.

## Reproduce

Reuse the frozen [round 192 fits](link-reader.md#replay) as OLD. Train three seeds with the same initial arrays and one-step data, then evaluate both on seed 975100 plus table size. Each command requires an exclusive GPU lease. Use FP32 highest matmul precision. Both literal splits are retention checks. Independent NumPy replay using uniform FP64 accumulation matched every action and pointer for all 30 models across 38 panels. An independent lookup evaluator also reproduced 2,280 counts for original and cut feedback runs.

```bash
python -m experiments.link_reader NEW --relative
python -m experiments.link_panel NEW --original OLD
```
