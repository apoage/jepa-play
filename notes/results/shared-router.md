# J241. Shared token router for held-layout transfer

**Overall gate:** PASS

A separate initialization check with JAX 0.12.2 on the RTX 3090 reproduced all three saved starting fingerprints. CPU initialization matched exactly for seeds 266 and 267. For seed 268 two of 128 float32 entries differed across devices, with maximum absolute difference 9.32 × 10⁻¹⁰ or less.

In the [initial run](shared-router.json) and [repeat](shared-router-repeat.json) on the same seeds, the router solved both paths in all 1,536 held-out pairs at step eight. Flipping the verbs or assigning equal weight to all six options each yielded zero correct pairs at step eight. The tables show the first run.

Moving the verb preserves its two direction probabilities by construction, even before training. Training taught the scorer which token and direction to favor. The test supplies clause boundaries, a start and eight updates. A fixed attention rule carries out the updates. The 128 learned parameters belong to the clause router alone.

Shared linear router trained 128 parameters per seed (`W` shape `(64, 2)`, no bias, logit scale `8.0`) on the exact J240 one-update 12-cycle task with random bindings and fixed verbs. Each of the three token embeddings receives two logits `8 * x_i @ W`, followed by a single softmax over 6 `(operator slot i, direction d)` options. Each option treats slot `i` as operator and mixes the remaining two slots in surface order (`d=0`) or reversed (`d=1`) into continuous key and value vectors. All three fits froze before test generation (512 paired paths, fresh banks, `W=0` uniform control on `held`).

> **Disclosure:** Built-in structural bias assumes exactly one operator, two ordered arguments, and reversal symmetry. Only router parameters (128) are counted. Moved layout predicts verb during training (`prefix` => `FOLLOWS`, `suffix` => `PRECEDES`), and that association is reversed on `held` (`suffix` => `FOLLOWS`, `prefix` => `PRECEDES`). Fresh seeds (266-268); not a paired comparison with J240 (263-265). No claim of general language.

## Training Layout Cell Counts

| Seed | follows_infix | precedes_infix | follows_prefix | precedes_suffix | follows_suffix | precedes_prefix | Cells OK | Layout SHA256 |
|---:|---:|---:|---:|---:|---:|---:|:---:|:---|
| 266 | 12299 | 12533 | 12324 | 11996 | 0 | 0 | True | `510c6abc0f3066b4` |
| 267 | 12364 | 12314 | 12310 | 12164 | 0 | 0 | True | `391bbcb83b729394` |
| 268 | 12417 | 12247 | 12200 | 12288 | 0 | 0 | True | `abc630b022030c3a` |

## Per-Seed Paired Accuracy (k1..k8)

| Seed | Condition | k1 | k2 | k3 | k4 | k5 | k6 | k7 | k8 |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 266 | infix | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 266 | seen | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 266 | held | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 266 | held_flipped | 3.52% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 266 | uniform | 41.99% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 266 | oracle | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 267 | infix | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 267 | seen | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 267 | held | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 267 | held_flipped | 4.10% | 0.39% | 0.20% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 267 | uniform | 42.58% | 0.00% | 0.20% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 267 | oracle | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 268 | infix | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 268 | seen | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 268 | held | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| 268 | held_flipped | 6.05% | 0.20% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 268 | uniform | 40.23% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 268 | oracle | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |

## Gates

| Seed | Prereq | Infix k1/k8 | Seen k1/k8 | Oracle | Held k1/k8 | Flip k8 | Unif k8 | Δflip | Δunif | Transfer | Pass |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 266 | True | 100.00%/100.00% | 100.00%/100.00% | True | 100.00%/100.00% | 0.00% | 0.00% | +100.00% | +100.00% | True | True |
| 267 | True | 100.00%/100.00% | 100.00%/100.00% | True | 100.00%/100.00% | 0.00% | 0.00% | +100.00% | +100.00% | True | True |
| 268 | True | 100.00%/100.00% | 100.00%/100.00% | True | 100.00%/100.00% | 0.00% | 0.00% | +100.00% | +100.00% | True | True |

## Routing Diagnostic (mean probability mass on correct operator+direction; scorer only)

| Seed | Condition | Verb | Layout | Opt | P(correct) | Mean probs [0..5] |
|---:|:---|:---|:---|---:|---:|:---|
| 266 | infix | follows | infix | 2 | 0.9782 | [0.005, 0.0047, 0.9782, 0.0024, 0.005, 0.0047] |
| 266 | infix | precedes | infix | 3 | 0.9797 | [0.0047, 0.0044, 0.0023, 0.9797, 0.0046, 0.0044] |
| 266 | seen | follows | prefix | 0 | 0.9782 | [0.9782, 0.0024, 0.005, 0.0047, 0.005, 0.0047] |
| 266 | seen | precedes | suffix | 5 | 0.9797 | [0.0047, 0.0044, 0.0046, 0.0044, 0.0023, 0.9797] |
| 266 | held | follows | suffix | 4 | 0.9782 | [0.005, 0.0047, 0.005, 0.0047, 0.9782, 0.0024] |
| 266 | held | precedes | prefix | 1 | 0.9797 | [0.0023, 0.9797, 0.0047, 0.0044, 0.0046, 0.0044] |
| 267 | infix | follows | infix | 2 | 0.9802 | [0.0052, 0.0029, 0.9802, 0.0036, 0.0052, 0.0029] |
| 267 | infix | precedes | infix | 3 | 0.9809 | [0.005, 0.0028, 0.0034, 0.9809, 0.005, 0.0028] |
| 267 | seen | follows | prefix | 0 | 0.9802 | [0.9802, 0.0036, 0.0052, 0.0029, 0.0052, 0.0029] |
| 267 | seen | precedes | suffix | 5 | 0.9809 | [0.005, 0.0028, 0.005, 0.0028, 0.0034, 0.9809] |
| 267 | held | follows | suffix | 4 | 0.9802 | [0.0052, 0.0029, 0.0052, 0.0029, 0.9802, 0.0036] |
| 267 | held | precedes | prefix | 1 | 0.9809 | [0.0034, 0.9809, 0.005, 0.0028, 0.005, 0.0028] |
| 268 | infix | follows | infix | 2 | 0.9813 | [0.0035, 0.0043, 0.9813, 0.003, 0.0035, 0.0043] |
| 268 | infix | precedes | infix | 3 | 0.9808 | [0.0036, 0.0042, 0.0036, 0.9808, 0.0036, 0.0043] |
| 268 | seen | follows | prefix | 0 | 0.9813 | [0.9813, 0.003, 0.0035, 0.0043, 0.0035, 0.0043] |
| 268 | seen | precedes | suffix | 5 | 0.9808 | [0.0036, 0.0042, 0.0036, 0.0043, 0.0036, 0.9808] |
| 268 | held | follows | suffix | 4 | 0.9813 | [0.0035, 0.0043, 0.0035, 0.0043, 0.9813, 0.003] |
| 268 | held | precedes | prefix | 1 | 0.9808 | [0.0036, 0.9808, 0.0036, 0.0042, 0.0036, 0.0043] |

This diagnoses verb/position recombination with explicit operator+direction structural bias on synthetic text only. No claim of natural language or novel vocabulary.
