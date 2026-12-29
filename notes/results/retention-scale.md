# Does width buy fewer training worlds?

Round 162 failed the sample-efficiency gate. Each cell below shows strict joint groups out of 64 at delay 4 for seeds 11, 12 and 13. The last column counts unsupported answers across all fits, delays and primary modes.

| Active / stored parameters | Training worlds | Groups | Unsupported |
|---|---:|---|---:|
| 12,808 / 18,540 | 16 | 55, 46, 57 | 390 |
| 12,808 / 18,540 | 128 | 62, 62, 59 | 0 |
| 63,634 / 72,634 | 16 | 63, 56, 53 | 900 |
| 63,634 / 72,634 | 128 | 64, 64, 63 | 6 |

Only the narrower 128-world condition passed the [joint gate](joint-retention.md). Wide with 16 worlds also needed to match narrow with 128 at every delay, avoid regression against narrow with 16, and gain five groups per fit at delay 4. It failed. This rejects the proposed substitution at this budget. The six unsupported answers in the strongest aggregate cell matter for deployment.

Use `experiments.retention_scale FITS` under a GPU lease followed by `experiments.retention_scale_eval FITS OUTPUT` as Python modules in fresh directories. Fixed 500 updates of 64 examples, policy only, FP32 highest, GRU widths 38 and 124, nested worlds starting at 821000, development 11 and primary 821500 through 821563. Larger fits cost more arithmetic. The silent-corruption stress remained unsolved.
