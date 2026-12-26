# J252. Paired aligned-inputs intervention on fresh worlds

**Overall gate (robustness):** FAIL
**Descriptive improvement (>=2 wins, 0 losses):** False

Training diagnosis only (4096 original training graphs per world, original sampled train goals, exact horizons `h in {1, 2, 3}`). Fresh paired seeds `291, 292, 293, 294` (`world = init`). For each seed, one J243 router is fit and frozen; both original and aligned-inputs (`w1` rows replaced with `abs(w1) * where(w2[:, 0] >= 0, 1, -1)`) heads are fit sequentially in one GPU lease and frozen before scoring. This is an architectural initialization prior only (no ongoing constraint during training). No test generation, teacher, or store. Both runs are judged separately with no generalization or population claims.

| Seed | Arm | Mono | g(0,0) | g(0,1) | g(1,0) | g(1,1) | Class | h1 Exact | h1 RV | h2 Exact | h2 RV | h3 Exact | h3 RV | Pool Empty | Pool PosRec | Last Loss |
|---:|:---:|:---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 291 | original | no | 0.5000 | 0.5027 | 0.4906 | 0.4888 | learned | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 65.58% | 100.00% | 0.00466 |
| 291 | aligned | yes | 0.5000 | 0.7174 | 0.7833 | 0.8856 | learned | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 65.58% | 100.00% | 0.00745 |
| 292 | original | no | 0.5000 | 0.4295 | 0.4691 | 0.4052 | learned | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 65.56% | 100.00% | 0.00470 |
| 292 | aligned | yes | 0.5000 | 0.7612 | 0.8370 | 0.9266 | collapsed | 82.76% | 0.00% | 67.24% | 0.00% | 46.68% | 0.00% | 100.00% | 0.00% | 0.46333 |
| 293 | original | no | 0.5000 | 0.4858 | 0.4490 | 0.4488 | learned | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 65.81% | 100.00% | 0.00469 |
| 293 | aligned | yes | 0.5000 | 0.7511 | 0.7058 | 0.8640 | collapsed | 83.06% | 0.00% | 69.04% | 0.00% | 45.34% | 0.00% | 100.00% | 0.00% | 0.50128 |
| 294 | original | no | 0.5000 | 0.4160 | 0.5832 | 0.4871 | learned | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 65.80% | 100.00% | 0.00485 |
| 294 | aligned | yes | 0.5000 | 0.7993 | 0.8192 | 0.9335 | collapsed | 84.47% | 0.00% | 67.92% | 0.00% | 45.00% | 0.00% | 100.00% | 0.00% | 0.49400 |

## Gate Summary

- Frozen controls valid: `True`
- All aligned arms strictly monotone in both arguments (all 4 corner edges): `True`
- Valid panel: `True`
- Aligned learned: `1/4` (need all 4 for PASS)
- Original learned: `4/4`
- Paired wins / losses / ties (learned, unlearned): `0 / 3 / (1, 0)`
- Descriptive improvement (>= 2 wins, 0 losses): `False`

## Pair Summary

- Seed 291: original=learned (mono=False, dc=-0.0139, dp=-0.0018); aligned=learned (mono=True, dc=+0.1683, dp=+0.1023)
- Seed 292: original=learned (mono=False, dc=-0.0243, dp=-0.0639); aligned=collapsed (mono=True, dc=+0.1654, dp=+0.0896)
- Seed 293: original=learned (mono=False, dc=-0.0370, dp=-0.0002); aligned=collapsed (mono=True, dc=+0.1130, dp=+0.1582)
- Seed 294: original=learned (mono=False, dc=+0.0711, dp=-0.0961); aligned=collapsed (mono=True, dc=+0.1342, dp=+0.1143)

## Replication and limits

The [original](aligned-inputs.json) and [repeat](aligned-inputs-repeat.json)
both failed. All four original heads learned in each run. With aligned
inputs only seed 291 learned, and 292 through 294 always abstained.
The table reports the first run. RV measures valid first actions among
reachable goals. PosRec measures recall over positive action bits.

This initialization makes both input effects positive at the outset.
Training can change them freely. The paired results argue against using
this initialization to stabilize training here. Four seeds cannot establish
the general reliability of the original initialization, especially given
the [earlier replication differences](match-sign.md). No held-out planning
was evaluated in this round.
