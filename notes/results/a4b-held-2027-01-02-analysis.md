# A4b · Reading the table is not choosing the question (provisional throughout)

A4HA | A4b | research analysis M | Why no advantage over imitation, and what separates fit failure from transfer failure?

**Register MISS; route MISS. Keep J1711.** The weights had to decide whether to answer, refuse or buy a particular observation, then use the reply to answer or refuse. They used the supplied table. But every billed P, S and T request cost the minimum. They never paid for a more informative alternative. On routes even a perfect finish after P's actual openings could not catch the rule that never asks. On registers much of the loss came *after* a correct opening. Merely extending reply memory would not fix both problems.

Evidence: [the committed report](a4b-held-2027-01-02.md) (R, `c0a02dc`, header, panel rows, `failed` and `intervals`) and training receipts/logs below. No DEV choice, new fit, rescore or held artifact access. [Plan](a4b-ask-plan.md) and source references describe the contract, not additional measurements.

## What the comparison measures

**Authorship.** The host supplies the possible edits, permutations, winner tables (two hypotheses × target and three probes × eight slots), availability, trust, prices, menu, service, clock, cap and interventions including scramble, state swap and erasure. Register winners come from a frozen forecaster. The sealed route adapter solves both hypothetical graphs: two 8×8×8 candidate-cost cubes per goal history, one hub masked per cube, canonical minimum first hops converted to winner indicators. No learned graph search. See R header, plan lines 17–24, 54–56, [adapter](../../experiments/a4g_routes.py#L23) and [accounting](../../experiments/a4b_score.py#L167).

**Feedback.** Offline supervision, not reward or inference-time coaching. P assigns information gain divided by price, normalized across informative probes; S imitates the written choice; T keeps its top mass on that choice and spreads the rest uniformly over other probes on multi-probe rows. All use the same scripted finish on a sampled probe, not necessarily their own opening. At test only an actual online request gets a report; no echo to the learner. Honest strict requires the exact opening and required finish in both worlds. The suffixes 0 and 3 are blank-tick delays, not service modes. Training uses three blanks; zero still has a report and a finish tick (plan lines 23–35, 41–48; [policy](../../jepa_play/a4b_policy.py#L95), lines 95–188).

**Observed contrasts.** P minus control, honest strict at three blanks, paired 95% intervals in percentage points, rounded from R `strict:all:*` (five final seeds; burn no seed for selection):

| Control | Register | Route |
|---|---:|---:|
| S | −1.3 to 11.0 | −11.2 to 5.2 |
| T | −0.9 to 1.3 | −4.6 to 0.0 |
| always | −2.8 to 10.3 | 57.6 to 73.8 |
| never | 15.0 to 23.4 | −26.7 to −11.2 |
| prompt-only | 52.0 to 61.0 | 62.2 to 77.9 |
| full scramble | 50.4 to 59.2 | 55.8 to 69.9 |

## Where the losses arise

Derived from R panel rows `J1711`, `always`, `never`, `P`, `S`, `T` and `opening:separable:probe`. Counts are histories, ranges across seeds, not confidence intervals.

| Panel | Common | Cheapest 1 | Cheapest 2 or 3 | No separator on disagreement | P exact opening | P strict, 0 blanks | P strict, 3 blanks |
|---|---:|---:|---:|---:|---:|---:|---:|
| Register / 21,504 | 7,407 | 11,401 | 2,071 | 625 | 18,808 | 7,407 | 10,590–13,021 |
| Route / 2,048 | 1,629 | 91 | 136 | 192 | 1,320–1,720 | 1,229–1,629 | 1,238–1,643 |

Derivation: J1711 has perfect honest openings, so `never` follows it on common and unresolved cases. `never` ignores reports; subtract half its covert refusals from total histories for common, then subtract common from its strict count for unresolved. `always` asks the first probe, so its exact openings count cheapest-1 histories. Subtract these from the report's separable denominator for the costlier stratum. Cross-check: J1711 contract calls divided by four (both worlds, honest and missing) equal the separable count. See [script rules](../../jepa_play/a4b_caller.py#L128) and plan lines 24, 34, 41.

- Calls equal credits for every fitted P/S/T row on both panels; prices are 1, 2, 3 (R tables; [prices](../../jepa_play/a4b_policy.py#L18)). Thus no billed higher-price question. On registers all three have 56,388 contract calls versus J1711's 53,888, identical opening **counts** of 18,808 (common plus cheapest-1), and zero-delay strict equal to the common count. This fits “commit on agreement, otherwise ask first” without proving every individual action from totals. Three-blank strict across P/S/T is 10,114–13,821 (including S-44-3). P loses 5,787–8,218 histories between exact opening and strict at that delay, by paired subtraction. Removing blanks hurts rather than helps; that suggests dependence on trained computation time, not simply forgetting over time.
- On routes `never` gets 1,821/2,048 from common and unresolved cases alone. Even P's best opening count, 1,720, is below that. The unresolved cases now outnumber the opportunities to win with the first probe; some seeds also miss common cases (R route `immediate_common`). Only 77–83 further P histories are lost after correct openings at three blanks. Different case mix matters; this is not evidence that the controller learned routing.

## Ranked explanations and discriminators

1. **Shared decision targets best explain the lack of a P advantage.** With two equally likely worlds and distinct targets, every separator resolves the same uncertainty; price sets the top choice. P/S/T opening argmax agrees in 64/64 logical cases, 48/48 admissible (R ADV-01); agreement and refusal fallbacks also coincide. Their differences concern gradient weights, not a better prescribed decision. Register `opening:all:S` and `:T` are both [0, 0] pp; route opening counts vary. The strict intervals do not establish equivalence. No separate training label strict score was logged. Executing the hard rule with its reply memory is the relevant reference, not the fitted S score. A consistent P win over both S and T under the original gates would distinguish useful distributional supervision from generic softening.
2. **The fitted choice rule misses useful probe comparisons.** This is the strongest direct evidence about the opening gap, not proof of intrinsic inability. Full scramble destroys target-slot information too. With target intact, R `opening:separable:probe` gives P and probe-only scramble the same 11,401/13,472 and 91/227 correct in every seed; both intervals [0, 0] pp. A positive advantage in every seed and positive lower bound here would show useful forecast-dependent selection. This null does not exclude probe sensitivity elsewhere, including at finish.
3. **Incomplete optimization, representation limits and generalization remain confounded.** The finish gap and training-delay dependence implicate the shared rollout as well as opening selection. The pooled recurrent readout must learn comparisons and bind the report to a hypothesis ([policy lines 66–113](../../jepa_play/a4b_policy.py#L66)). Neither impossibility nor sufficient optimization follows from falling mean losses. Train parity below would distinguish a failure already present in training from one specific to new histories or timing.
4. **A menu ceiling is contradicted.** J1711 is a written comparator, not the flagship, a history lookup or the exact-interpreter oracle. It uses the same forecast menu, commits on agreement, otherwise picks the cheapest permitted separator or declines, retains a reply byte and commits only to a uniquely supported target. Only `oracle` substitutes truth slots ([caller](../../jepa_play/a4b_caller.py#L193); plan line 34). Slots, all probes and refusal are legal at opening; slot or refusal at finish suffices even without blanks. J1711 gets 21,504/21,504 and 2,048/2,048 honest strict at both delays (R J1711 rows). This witnesses interface sufficiency, not representability by this GRU or safety under covert substitution.

### Training evidence

Source: external `a4b-fits-20270102d/<arm>:<seed>/updates.jsonl`, checked against each `receipt.json` log digest, seeds 41–45. Every fit has sequential updates 1–2,048 and lower last-window than first-window mean loss. Equal seed means of total loss over inclusive windows, then last-window means of `terms` (opening, online finish; policy lines 166–188). Last columns are individual minibatches, not window means.

```text
arm          1–128  897–1024 1921–2048   open   finish   seed41 first last
P           3.6201   0.4859   0.4647    0.3091  0.1556     5.9433  0.4151
S           3.5337   0.3753   0.3517    0.1926  0.1591     5.9854  0.2947
T           3.6175   0.4852   0.4631    0.3077  0.1555     5.9428  0.4126
prompt-only 3.8294   3.2006   3.1578    1.5998  1.5580     5.9242  3.0314
```

S's hard opening labels have a different entropy floor from soft P/T. Similar finish losses on sampled questions do not measure paired on-policy success. No train strict accuracy for the fits or J1711 appears in these logs or fit receipts; we cannot say P approached train parity.

## Next decision (proposals only)

First ask: **Can the frozen fits reproduce J1711 on training histories before changing the model?** Cost: inference and recount only, all final seeds on the same train histories, both worlds, both delays and contract modes. Compare on-policy exact openings by price/common/unresolved, strict pairs, bills and post-opening losses to J1711 and greedy labels; separately force the same correct probe to isolate finish errors. Check relabeling, ties, swap and erasure. Exact train decision and bill parity would refute a train reproduction deficit; parity only at the trained delay isolates timing sensitivity. A train miss alone cannot distinguish capacity from optimization.

- If train parity fails, predeclare a longer matched fit with fixed train parity checkpoints. Cost: additional updates for every arm and seed. Persistent price and finish misses despite lower loss falsify sufficiency of that extra budget.
- If that fails, compare a learned cross-hypothesis interaction and reply-binding state against pooling on the unchanged menu. Cost: new implementation, parameter/work accounting and matched fits. Require a constructive train-only check that the class can implement the comparator, not a host-supplied winning probe. Failure on separator or reply twins rejects that implementation; train success alone earns no transfer claim.

No retuning on these panels. Any future claim needs a new preregistered evaluation with unchanged conjunctive gates and independent transfer. R `failed` includes needless calls, timeouts, unsupported commitments, retention, swap, erasure, relabeling and spend failures; do not infer a cause for the equivariance failures from aggregates. Covert remains separate stress. Retire preference at this budget (R `dispositions`; plan lines 45–56, 73).

## Capability entry · provisional

A4b challenger, cohort `339f060c` (R header), not a flagship update. Example P:41 `last.npz` SHA-256 `5b0aa292b9389e1053f1ca01bd0e0c555a348937ec2ed8027231356c3de7c0d2` (fit receipt, not a selected winner). Plan lines 23, 28: 2,477 trainable controller values, 12,576 frozen register values, Adam batch 128, 2,048 updates; at most an opening and finish. The weights produce actions; the host still supplies the problem representation and execution. Verified table dependence, no verified gain in selective asking, no evidence of emergence or learned trust. No flagship regression test or warm text latency measurement here; R records no rendering during scoring.

Runnable [demo](../../demos/a4b.md#run) from the checkout with the project environment and a fresh scratch directory. This uses a planted fixture, not the fitted result; host narration and asynchronous latent tiles are replay infrastructure. Not run in this analysis.

```sh
SCRATCH=$(mktemp -d "${TMPDIR:?}/a4b.XXXXXX")
JAX_PLATFORMS=cpu python -m demos.a4b fixture --output "$SCRATCH/bundle"
JAX_PLATFORMS=cpu python -m demos.a4b replay --bundle "$SCRATCH/bundle/bundle.json" --seed 41 --task register,route --retrieval off,on --modes all --worlds both --cases first-per-stratum --renderer blocked --output "$SCRATCH/blocked"
```

Failure history · 2027-01-02 (R): register MISS, route MISS; no advantage established over hard imitation or softening, probe-selection contrast zero, below never on transfer. No replacement, promotion or node closure.
