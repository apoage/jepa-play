# S loses state separation before it loses effective rank

SDIAG | A3 (joint evidence: A4b) | research | Why did the shuffled predictor fail, and what train-only test would separate explanations? **Provisional throughout, 2 January 2027.** No new fit, held read, scoring, node change or waiver.

Keep both v1 blocks. If the owner wants a successor, first pilot a common online geometry penalty on paired J/S. The earliest saved intermediate weights show S's online codes already bunched together while its stopped target still distinguishes states. That points to the online side as the first place to intervene. It does not show that EMA initiated collapse.

## What the fits recorded

Each row below cites its own directory in `a3-fits-20270102/`. J learns clean transitions, S gets reassigned actions but unchanged starts and successor IDs, R gets clean transitions and padded one-hot targets. Within seed the initial online hashes (`updates.jsonl`, first `before`) and initial encoder statistics match. J and S start with identical goal books. The harness authored the graph, forks, prefix truths, action reassignment, goals, readout and gates; Adam trained the encoder and matrix bank, not the stopped target. No teacher, reward or held feedback; no evidence here of autonomous planning, transfer or an emergent decision. See [A3P](a3-predictive-plan.md):9,29–42 and `jepa_play/a3_models.py`:40–143.

Goal book: each cell is mean distinct-pair squared distance / entropy effective rank / mean coordinate population variance (space separated). Columns are steps 0, 100, 750, 1500. `report.json:history[step].slices.goal` except 100: read `first100.json:updates` and `partial.npz:step`, evaluate archived EMA on the identity basis (R: fixed raw book). This is a derived snapshot, not an extra logged census. Used float64 tanh-approximate GELU and unit rows, squared centered singular values divided by eight for covariance eigenvalues; same reconstruction on `final.npz` agrees with final report within relative tolerance 1e-4. See `experiments/a3_fit.py`:96–121 and `jepa_play/a3_models.py`:51–80,146–160. Numerical rank **7 throughout** at these samples. Spread and variance are dependent: spread = 2 × 8/7 × 32 × variance. Frozen floors respectively .5, 4, .01, numerical rank 6 [A3P:42].

```text
fit     0                         | 100                      | 750                       | 1500
J31 1.9569 5.7962 0.026754 | 1.8013 5.6272 0.024627 | 1.6499 6.5384 0.022557 | 1.6503 6.5416 0.022563
S31 1.9569 5.7962 0.026754 | 1.2715 5.6606 0.017384 | 0.0093796 3.9821 0.00012824 | 0.0017295 2.3052 2.3645e-05
R31 2 7 0.027344 | 2 7 0.027344 | 2 7 0.027344 | 2 7 0.027344
J32 2.0105 5.2571 0.027487 | 2.0746 5.2645 0.028364 | 2.2214 6.5445 0.030371 | 2.2217 6.5458 0.030375
S32 2.0105 5.2571 0.027487 | 1.5619 5.122 0.021354 | 0.010361 4.2456 0.00014166 | 0.0017718 2.9176 2.4224e-05
R32 2 7 0.027344 | 2 7 0.027344 | 2 7 0.027344 | 2 7 0.027344
J33 1.9255 5.9335 0.026326 | 1.725 5.9003 0.023584 | 1.7195 6.7802 0.023509 | 1.7197 6.7806 0.023512
S33 1.9255 5.9335 0.026326 | 1.1514 5.8873 0.015742 | 0.0096226 4.6078 0.00013156 | 0.0019858 2.9953 2.715e-05
R33 2 7 0.027344 | 2 7 0.027344 | 2 7 0.027344 | 2 7 0.027344
J34 1.9837 6.0802 0.027121 | 2.0256 6.2692 0.027694 | 2.0335 6.8473 0.027801 | 2.0334 6.8473 0.027801
S34 1.9837 6.0802 0.027121 | 1.5308 6.0267 0.020929 | 0.0072409 4.9018 9.8996e-05 | 0.0010886 3.5176 1.4883e-05
R34 2 7 0.027344 | 2 7 0.027344 | 2 7 0.027344 | 2 7 0.027344
J35 1.8715 5.7621 0.025587 | 1.7662 5.8632 0.024147 | 1.7053 6.8234 0.023314 | 1.7053 6.8236 0.023314
S35 1.8715 5.7621 0.025587 | 1.2308 5.7936 0.016828 | 0.0065507 4.7713 8.956e-05 | 0.0011956 3.1464 1.6346e-05
R35 2 7 0.027344 | 2 7 0.027344 | 2 7 0.027344 | 2 7 0.027344
```

Paired comparison (J then S in each cell). E = online spread, G = goal spread, gap = root mean squared Euclidean distance between corresponding online and EMA codes, **not** target velocity. Sources as above, `online_1..4` and `ema_0..3` in bias/bias/weight/weight order for 100 and final gap, `report.json:history[step].online_encoder` for later spreads. No per-update target trajectory.

```text
seed E100           | gap100          | G100          | E750             | E1500            | gap1500
31 1.5434 0.31109 | 0.36924 0.50403 | 1.8013 1.2715 | 1.6501 0.0062806 | 1.6504 0.0015608 | 0.00015429 0.0022288
32 2.0927 0.44442 | 0.34666 0.56321 | 2.0746 1.5619 | 2.222 0.0069031 | 2.2217 0.001583 | 1.7147e-05 0.0026562
33 1.355 0.25809 | 0.3859 0.48406 | 1.725 1.1514 | 1.7196 0.0066801 | 1.7198 0.0017973 | 5.8236e-05 0.0023589
34 2.0084 0.42351 | 0.40384 0.57172 | 2.0256 1.5308 | 2.0334 0.0046513 | 2.0334 0.0010033 | 2.251e-06 0.002178
35 1.4397 0.28532 | 0.40515 0.49592 | 1.7662 1.2308 | 1.7053 0.0043275 | 1.7053 0.0010589 | 2.6424e-06 0.0022323
```

Loss and update traces sampled at 1, 100, 750, 1500 on each side of the bar: `updates.jsonl:count,loss | norm`. Left is pre-update minibatch total (shuffled for S), not clean census or pure MSE; right is Adam update norm, **not raw gradient norm** (`a3_models.py`:97–119). All rows checked for consecutive counts, finite flag, positive norm and changed online hash. Samples do not imply monotonicity.

```text
J31 2.0166 0.71682 2.841e-05 1.75e-06 | 0.11675 0.066383 0.00096668 2.6139e-05
S31 2.0102 0.76016 0.0052034 0.0017509 | 0.11674 0.053142 0.0029625 0.002005
R31 2.0228 1.0966 0.033003 0.0010241 | 0.11675 0.063825 0.021521 0.0062821
J32 2.0583 0.92231 0.00013002 1.3832e-08 | 0.11675 0.066001 0.0015895 6.5496e-06
S32 2.029 0.9599 0.0055835 0.0017231 | 0.11675 0.061052 0.0021804 0.0015152
R32 2.0014 1.4426 0.029395 0.002294 | 0.11674 0.055162 0.018831 0.012511
J33 1.9884 0.97185 1.7555e-06 2.6886e-07 | 0.11675 0.068345 0.0002272 1.0635e-05
S33 2.0069 0.69859 0.0053901 0.0018179 | 0.11675 0.052087 0.002244 0.0015298
R33 1.9996 1.5419 0.021436 0.00068 | 0.11675 0.059343 0.015882 0.0095023
J34 1.9734 1.142 3.4992e-07 2.6788e-12 | 0.11675 0.072446 8.172e-05 4.187e-07
S34 2.0069 1.1323 0.0043104 0.0014496 | 0.11675 0.075292 0.0018248 0.0011449
R34 1.9834 1.5401 0.030992 0.0022665 | 0.11675 0.059662 0.022984 0.011101
J35 1.9993 0.83988 2.1737e-07 3.8631e-12 | 0.11675 0.068584 0.00012319 4.8678e-07
S35 1.984 0.79574 0.0039764 0.0014684 | 0.11675 0.060253 0.0018951 0.0012652
R35 1.9305 1.3446 0.017906 0.0012087 | 0.11673 0.058333 0.020684 0.0072384
```

## Competing explanations, in order

1. **Loss of reliable action information favors averaging; EMA follows.** For unit prediction z and stopped unit target y, conditional expected distance squared is `2 − 2 z·E[y|observed inputs]`. A broad successor mixture rewards pointing along its mean when nonzero, not recovering each successor. The start still carries information; random row permutation allows self-matches and repeated colors. S's length/slot/tick changed fractions span .89503–.90724 (`report.json:changed_fractions`), not proof of independence. Gradients reach E through prediction only; .99 old/.01 new parameter averaging after Adam can then narrow the target cloud, making subsequent errors cheaper. No gradient directly rewards moving the target. The online SD term costs at most .1 × .1² = .001 even at complete collapse (`a3_models.py`:97–143). This bound is not a gradient comparison.

   Signature present: by 100 every S online spread is below .5 (diagnostic, not a gate), every S goal still clears all floors, and every S gap exceeds paired J. At 750 all S goal scales fail but only S31 fails effective rank; at 1500 all fail both despite full numerical rank. The unit vectors lose angular separation, not norm. Final clean color spreads .00015091–.00036981, strict accuracy .21289–.35652 across S lengths/seeds; J/R attain 1 at each length (`report.json:history.1500.{slices,lengths}`, [fits](a3-fits-20270102.md):46). All S audits stop at goal (`audit-failure.json`). A small loss did not buy a usable comparator.
2. **Predictor averaging alone may suffice even with distinct goals.** Expect clean per-color predictions to bunch while a fixed or constrained book stays wide. No shuffled fixed-target arm; R changes both alignment and target. The snapshots cannot establish onset within the first 100 steps or separate EMA amplification from this alternative. A preserved book but failed color slices under C below would support it.
3. **Skipped updates, bad initialization or rank-first failure** fit poorly: matched starts, similar first update norms, continued movement and the scale/rank ordering above. No raw gradient series to exclude optimizer effects. An independent shuffle/EMA replay or direct raw-gradient traces could expose a defect; this is not that audit.

Joint corroboration, not another independent initialization: `jx-fits-pilot-seed31-20270101-2354/31.log`:12 says `S predictor gate`; `31/S.json` as recounted in OR4 §1 and ZC-R-JX §§1–2 gives spread 1.956895 → .009087 → .001665 at 0/750/1500, effective rank 4.028617 at 750 then 2.386604; J/R pass train. Here S means Sh, **not** the J+S scripted policy ([joint protocol](jx-joint-protocol.md):36–40). Neither protocol accepts geometric collapse as the desired negative.

## Owner decision: prospective proposals only

All new constants below are design choices, not findings. Preserve A3P:29–52, including the same shuffle, training budget, paired batches, last checkpoint, geometry and accuracy gates. No clean-action training path for S. The desired collapse is of **action-dependent success**, not state diversity. For either proposal, additionally predeclare a train-only check: on every length and seed compare native strict both-goal accuracy to the same frozen predictor with candidate forecasts exchanged while goals and labels stay fixed. Require J native ≥.80 and native minus swapped ≥.50; require S native <.80 and absolute native-minus-swapped ≤.10. Reject the pilot on any breach, failed geometry or shuffle audit. A geometry-only “pass” without testing action use is vacuous; if S passes the real predictor criterion despite verified reassignment, investigate residual cues or leakage, never count that as a rescue. Weak S with healthy geometry is intended, not proof of zero mutual information. No held inference from this diagnostic.

- **B — periodic stopped copy.** Initialize target from online as before. Replace EMA in every archive by exact post-Adam encoder copies at positive multiples of 250 only, including 1500; hold fixed between, stop gradients, use the last copy for J/S comparison. R/D readouts unchanged. Log online, prediction and target spreads immediately before and after each copy. If S merely contracts in jumps or fails any final slice, slowing feedback did not suffice. A last-copy jump also risks a book not matched to its predictor.
- **C — online separation.** Keep EMA and the original SD penalty. Add `mean_{i≠j} (E(i)·E(j))²` with coefficient 1 on all ordered distinct pairs of the eight unit online node codes every update, all arms. No successor IDs, goals, whitening at evaluation or prediction-floor loss. This penalizes coincident codes without forcing color slices to pass; it may bias J toward raw-like geometry, so any comparison concerns this new package only. Failure of the book falsifies adequate stabilization; failure only of predictions falsifies sufficient propagation. Apply the action check above even if geometry passes.

Cost anchor for **each**: J31 charged process 61.550522 plus separate cold replay 16.575543 = 78.126065 CPU-s (`J31/{process-exit,replay-process-exit}.json`, [fits](a3-fits-20270102.md):19–25). Use that as a rough sentinel allowance, not a measured successor cost or ceiling. Copy logging and Gram gradients may change compilation and runtime. Re-time the first 100 and cold replay and reproject all charges including setup and prior before release; v1's projected sentinel was 62.103639 CPU-s, not its actual charge (`release-gate.json`).

| Owner option | Prospective scope | Decision value |
|---|---|---|
| Keep v1 stopped | No new fits | Preserves both refusals; no comparison. |
| B | J/R/S/D × 31–35 | Tests feedback cadence, not initial online drift. |
| C | Same full matrix | Directly tests the earliest observed failure; more expensive than screening. |
| **Pilot C first (recommended)** | J/S × 31,32 only, train only | Fixed first pair of seeds, not best seeds. Stop if either fails. Otherwise seek review for a fresh full matrix, not promotion or a sweep. |

A permanently frozen random node book would remove the learned-target question, so it is not one of the proposed replacements. Require owner direction, independent implementation checks, new version and pre-fit lock with exposure/disjointness audit. No pilot checkpoint substitution. Joint needs separate authorization and its complete predictor/policy pairing ([joint protocol](jx-joint-protocol.md):36–40; OR4 §1). No change to either held door.
