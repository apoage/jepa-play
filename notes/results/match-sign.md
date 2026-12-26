# J251. Paired match-sign intervention on fresh worlds

**Overall gate:** FAIL

Training diagnosis only (4096 original training graphs per world, original sampled train goals, exact horizons `h in {1, 2, 3}`). Fresh paired seeds `287, 288, 289, 290` (`world = init`). For each seed, one J243 router is fit and frozen; both original and reflected-similarity (`w1[0, :]` negated) heads are fit sequentially and frozen before scoring. No constraints during training, no test generation, teacher, or store.

| Seed | Arm | Polarity | g(1,1)-g(0,1) | Class | h1 Exact | h1 RV | h2 Exact | h2 RV | h3 Exact | h3 RV | Pool Empty | Pool PosRec | Last Loss |
|---:|:---:|:---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 287 | original | negative | -0.16449 | collapsed | 84.23% | 0.00% | 68.87% | 0.00% | 45.31% | 0.00% | 100.00% | 0.00% | 0.46871 |
| 287 | flipped | positive | +0.12432 | collapsed | 84.23% | 0.00% | 68.87% | 0.00% | 45.31% | 0.00% | 100.00% | 0.00% | 0.46820 |
| 288 | original | negative | -0.02165 | collapsed | 83.40% | 0.00% | 68.80% | 0.00% | 44.80% | 0.00% | 100.00% | 0.00% | 0.48634 |
| 288 | flipped | positive | +0.02981 | learned | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 65.67% | 100.00% | 0.00533 |
| 289 | original | negative | -0.21376 | collapsed | 82.81% | 0.00% | 68.92% | 0.00% | 46.00% | 0.00% | 100.00% | 0.00% | 0.47868 |
| 289 | flipped | positive | +0.17414 | collapsed | 82.81% | 0.00% | 68.92% | 0.00% | 46.00% | 0.00% | 100.00% | 0.00% | 0.47881 |
| 290 | original | negative | -0.11761 | learned | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 65.28% | 100.00% | 0.00433 |
| 290 | flipped | positive | +0.11394 | collapsed | 83.40% | 0.00% | 67.11% | 0.00% | 45.34% | 0.00% | 100.00% | 0.00% | 0.48743 |

## Gate Summary

- Valid panel (one positive and one negative arm per pair): `True`
- Positives learned: `1/4` (need all 4)
- Negatives collapsed: `3/4` (need >= 3)

## Plain Init Outcomes

- Seed 287: plain=negative -> collapsed (delta=-0.16449); flipped=positive -> collapsed (delta=+0.12432)
- Seed 288: plain=negative -> collapsed (delta=-0.02165); flipped=positive -> learned (delta=+0.02981)
- Seed 289: plain=negative -> collapsed (delta=-0.21376); flipped=positive -> collapsed (delta=+0.17414)
- Seed 290: plain=negative -> learned (delta=-0.11761); flipped=positive -> collapsed (delta=+0.11394)

## Replication and limits

The [original](match-sign.json) above and [repeat](match-sign-repeat.json)
both failed. RV counts valid first actions among reachable goals. PosRec
measures recall over positive action bits across all three horizons.

| Run | Positive arms learned | Negative arms collapsed | Learned seeds, original weights | Learned seeds, reflected weights |
|---|---:|---:|---|---|
| Original | 1/4 | 3/4 | 290 | 288 |
| Repeat | 1/4 | 1/4 | 288, 289, 290 | 288 |

Within each run the arms shared a frozen router. Across runs the initial
fingerprints, training data and batch hashes matched, but all four trained
router fingerprints differed. The original arms for 288 and 289 changed
from collapsed to learned. We cannot isolate the cause of those changes.
All original arms started negative here, so polarity and reflection are
confounded in this panel. A positive match preference at p=1 was neither
necessary nor sufficient for fitting the sampled training goals. We did
not test transfer.
