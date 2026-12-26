# J234: Missing Link (Learned One-Step Absence Stopping)

**Overall gate:** PASS

Both the [initial run](missing-link.json) and [independent repeat](missing-link-repeat.json) passed on the same seeds. Each located all 3,072 missing hops and sources across paired arms, with 384 cases per depth and zero silent misses. Complete and irrelevant deletions were also perfect. A fixed cosine threshold of 0.5 tied the learned detector. This supports gap localization in these templates. It gives no evidence that fitting the threshold helped. Batched audit traces include steps beyond the first stop. Only the first hit determines the decision.

## Config & Disclosure

- Seeds: `[250, 251, 252]` (core: unchanged J232 `50,950` params; head: `2` scalar params `w, b`).
- Head training: J229 train cycles (`4,096`), fresh entity bank offset `seed*1000+9`, two 11-clause cases per cycle (missing outgoing edge of start vs present outgoing edge of successor). Feature: max cosine of current state against clause keys. Adam `0.05`, full batch `1000` updates, `w=b=0` init.
- Test: J233 `generate(seed)` with `512` pairs per seed, both `control` and `crossed` arms, fresh entity bank offset `seed*1000+5`. Conditions: `complete` (22 clauses), `missing` (drop `h`-th edge on queried path, `h=1+i%8`), `irrelevant` (drop `h`-th edge on other path).
- Disclosure: fixed grammar, supervised missing detector, unique successor, and supplied max depth 8. No claim of arbitrary gaps or reliability under conflict.

## Per-Seed Head Fits

| Seed | Boundary | Train Acc | Head Loss | Core Freeze | Head Freeze | Disjoint |
|---:|---:|---:|---:|:---|:---|:---|
| 250 | 0.6119 | 100.0000% | 0.6931->0.0089 | True | True | True |
| 251 | 0.6219 | 100.0000% | 0.6931->0.0093 | True | True | True |
| 252 | 0.6090 | 100.0000% | 0.6931->0.0088 | True | True | True |

## Learned Stopping Results

| Seed | Arm | Complete | Irrelevant | Missing | Early | Late | Wrong Src | Silent | Zero Silent | Pass |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|:---|:---|
| 250 | control | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | True | PASS |
| 250 | crossed | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | True | PASS |
| 251 | control | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | True | PASS |
| 251 | crossed | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | True | PASS |
| 252 | control | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | True | PASS |
| 252 | crossed | 100.00% | 100.00% | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | True | PASS |

## Controls Comparison (Exact Accuracy)

| Seed | Arm | Rule | Complete | Irrelevant | Missing | Silent |
|---:|:---|:---|---:|---:|---:|---:|
| 250 | control | learned | 100.00% | 100.00% | 100.00% | 0.00% |
| 250 | control | never_stop | 100.00% | 100.00% | 0.00% | 100.00% |
| 250 | control | always_stop_1 | 0.00% | 0.00% | 12.50% | 0.00% |
| 250 | control | fixed_cos_0_5 | 100.00% | 100.00% | 100.00% | 0.00% |
| 250 | crossed | learned | 100.00% | 100.00% | 100.00% | 0.00% |
| 250 | crossed | never_stop | 100.00% | 100.00% | 0.00% | 100.00% |
| 250 | crossed | always_stop_1 | 0.00% | 0.00% | 12.50% | 0.00% |
| 250 | crossed | fixed_cos_0_5 | 100.00% | 100.00% | 100.00% | 0.00% |
| 251 | control | learned | 100.00% | 100.00% | 100.00% | 0.00% |
| 251 | control | never_stop | 100.00% | 100.00% | 0.00% | 100.00% |
| 251 | control | always_stop_1 | 0.00% | 0.00% | 12.50% | 0.00% |
| 251 | control | fixed_cos_0_5 | 100.00% | 100.00% | 100.00% | 0.00% |
| 251 | crossed | learned | 100.00% | 100.00% | 100.00% | 0.00% |
| 251 | crossed | never_stop | 100.00% | 100.00% | 0.00% | 100.00% |
| 251 | crossed | always_stop_1 | 0.00% | 0.00% | 12.50% | 0.00% |
| 251 | crossed | fixed_cos_0_5 | 100.00% | 100.00% | 100.00% | 0.00% |
| 252 | control | learned | 100.00% | 100.00% | 100.00% | 0.00% |
| 252 | control | never_stop | 100.00% | 100.00% | 0.00% | 100.00% |
| 252 | control | always_stop_1 | 0.00% | 0.00% | 12.50% | 0.00% |
| 252 | control | fixed_cos_0_5 | 100.00% | 100.00% | 100.00% | 0.00% |
| 252 | crossed | learned | 100.00% | 100.00% | 100.00% | 0.00% |
| 252 | crossed | never_stop | 100.00% | 100.00% | 0.00% | 100.00% |
| 252 | crossed | always_stop_1 | 0.00% | 0.00% | 12.50% | 0.00% |
| 252 | crossed | fixed_cos_0_5 | 100.00% | 100.00% | 100.00% | 0.00% |
