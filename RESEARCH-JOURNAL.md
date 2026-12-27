# Knot research journal

[Current controller and examples](README.md) · [Research accounting](ideas/10-research-path.md) · [Results by experiment](notes/results/)

## Archived progress through round 80

The roadmap covers the first 80 rounds of the revised research plan through J481.
The latest controller has 15,727 FP32 entries. It operates in synthetic branch
worlds with a fixed set of seven actions. General reasoning remains open.

**[Round 80 audit](ideas/10-research-path.md#eighty-round-trajectory-audit) · Gate B remains open.**
The [new fits](notes/results/investigate.md) learned to investigate a mismatch,
return and later abstain on the same input. They solved all 96 short-delay
groups on each machine. At the longest delay the counts fell to 88/96
and 90/96. No fit passed every investigation and memory requirement.
The [previous policy](notes/results/revisit.md) missed every hidden branch
goal even though its state supported [selective edits](notes/results/choice-edit.md).

- [Written revision rule (J327–328)](notes/results/authored-revision.md).
  The authored controller matched a simple script on 4,608 live episodes.
- [Learning around the rule (J330–331)](notes/results/plan-transplant.md).
  Transferring part of that circuit improved fresh results to 426/576 complete
  groups from 24/576. The trained controllers still gave 262 unsupported answers.
- [Plan intervention (J332–333)](notes/results/plan-swap.md).
  Exchanging the copied plan coordinate changed decisions inconsistently across
  three trained controllers. Only one met the intervention threshold.
- [Freezing the operation (J334–335)](notes/results/protect-operation.md).
  Unsupported answers fell from 260 to 148 while read errors increased.
- [Choosing a second lookup (J339–341)](notes/results/live-updates.md).
  The written controller and script passed all 128 groups. Trained fits
  passed 46, 115 and 0. The [round 35 audit](ideas/10-research-path.md#thirty-five-round-trajectory-audit)
  explains why autonomous control remains open.
- [Mixed-depth practice (J342–344)](notes/results/depth-practice.md).
  Repeated retrieval gained 79 complete groups but single retrieval lost 96.
- [Choosing a sensor from sampled outcomes (J345–347)](notes/results/sensor-choice.md).
  Each fit made 1,536 correct choices from 1,536 fresh cases without expert
  action labels. The harness still determines when the model acts.
- [Two successive probes (J348–350)](notes/results/probe-pair.md).
  The same frozen fits repeated their first choice in every case. Resetting
  state between requests restored perfect performance.
- [Training across requests (J351–353)](notes/results/boundary-practice.md).
  With continuous training, the three fits switched correctly on 3,062 of
  3,072 attempts. Matched restart controls never switched. The harness
  still scheduled both decisions.
- [Choosing when to inspect (J354–356)](notes/results/echo-timing.md).
  All three fits missed every case at the unseen delay. The
  [round 40 audit](ideas/10-research-path.md#forty-round-trajectory-audit)
  separates timing from remembering which side to inspect.
- [Matched echo decisions (J358–359)](notes/results/echo-pairs.md).
  At the unseen time all three frozen fits ranked the correct side first
  among the two inspections on every echo. None solved a matched action pair.
- [Authored timing circuit (J360–361)](notes/results/echo-circuit.md).
  Written weights solved all 2,048 ordinary episodes and failed all 512
  deliberate partial matches. Learning the comparison remains open.
- [Learning when to inspect (J362–364)](notes/results/echo-plastic.md).
  Training 260 entries on top of a written comparison and side memory
  solved every ordinary case in three fits. All partial matches still failed.
- [Learning the side update (J365–367)](notes/results/echo-latch.md).
  All six fits inspected at the correct time on ordinary cases but always
  chose side 2, giving 50% accuracy and zero complete groups.
- [Frozen side probe (J368–369)](notes/results/latch-probe.md).
  The side was readable initially. After six distractors the designated
  value tied in 762/768 opposite-side pairs across connected fits.
  See the [round 45 audit](ideas/10-research-path.md#forty-five-round-trajectory-audit).
- [Two initial gate values (J370–371)](notes/results/gate-start.md).
  Three fits completed 128, 38 and 128 of 128 groups. The random baseline
  completed zero. The reliability criterion failed.
- [Continuous memory across two requests (J372–373)](notes/results/echo-rearm.md).
  An authored change solved all 4,096 switches of side. The original
  solved zero.
- [Learning the memory update (J374–375)](notes/results/rearm-fit.md).
  All three supervised fits solved 8,192 pairs each. Blocking timing at
  the memory gate cost every fit 2,048 switches in one direction.
- [Starting a new search from internal state (J377–379)](notes/results/branch-rearm.md).
  A written controller solved 1,536 paired searches with no reset cue.
  Resetting memory after each return cut that to 192.
- [Learning when to resume (J381–382)](notes/results/resume-fit.md).
  All three fits solved every paired search. Nine training states covered
  every noninitial detector input. The [round 50 audit](ideas/10-research-path.md#fifty-round-trajectory-audit)
  explains why the next test returns to learned branch choice.
- [Remembering a branch across two problems (J384–387)](notes/results/chain-preview.md).
  The continuous fits solved 504–512 of 512 familiar-delay pairs.
  Longer delays cut this to 348–417. All three gave unsupported answers.
- [Locating the first wrong action (J388–390)](notes/results/chain-effects.md).
  On long pairs 76–98% of first errors happened during distractors.
  Removing one from the second problem repaired 63–95% of failures
  that followed a correct first problem.
- [Training the core to hold a decision (J391–393)](notes/results/chain-stability.md).
  Penalizing state changes between consecutive distractors lifted long-pair
  success by 11–13 percentage points over plain training with the same
  15,727 parameters. All three fits still gave unsupported answers.
- [Learning when to backtrack (J394–396)](notes/results/revise.md).
  The stability-trained fits solved 575–576 of 576 cases within budget.
  Resetting memory after returning cut that to 377–384. The task used
  supervised demonstrations and a fixed fork landmark.
- [When to stop searching (J397–399)](notes/results/absence.md).
  The same frozen fits stopped at the first missing route in 378–384
  of 384 changed cases. None solved a two-miss case. The
  [round 55 audit](ideas/10-research-path.md#fifty-five-round-trajectory-audit)
  separates learned backtracking from evidence-based stopping.
- [Learning when to stop (J400–402)](notes/results/evidence.md).
  With two-miss demonstrations the policy tried both sides and stopped
  immediately in 189–191 of 192 cases, up from 109–167 without them.
  All six fits still made invalid moves and stopped early on other cases.
- [Supervising working memory (J403–405)](notes/results/attempts.md).
  Two of three fits trained to track which routes they tried passed both
  tasks. Tracking route identity gained at most one immediate stop in 192
  over tracking the distinct count. Neither approach passed across seeds.
- [One controller for revision and retrieval (J406–409)](notes/results/joint-control.md).
  Two stable fits solved all 576 offline revision episodes. Every fit gave
  unsupported answers with the memory task. All 2,049 sampled visual
  segments matched their latents.
- [Where unsupported answers start (J410–412)](notes/results/route-repair.md).
  Supplying the correct branch recovered 51 of 90 cases but introduced
  four new unsupported answers. Of the 42 left, 39 involved no read.
- [Checking the goal before answering (J414–416)](notes/results/answer-skip.md).
  A fixed comparison removed 24 of 50 unsupported answers without losing
  a success. The other 26 followed swapped replies to the right destination
  from the wrong branch.

Earlier work on language, planning and retrieval includes
[frozen planner transfer (J190)](notes/results/frozen-transfer.md),
[learned word transfer (J192)](notes/results/word-transfer.md),
[planning from learned words (J193)](notes/results/word-lookahead.md),
[local role binding (J195)](notes/results/role-binding.md),
[weight averaging on fresh worlds (J199)](notes/results/averaged-roles.md),
[asking for a missing value (J203)](notes/results/selective-read.md),
[checking replies (J204)](notes/results/reply-check.md),
[alternative starts (J206)](notes/results/bin-witness.md),
[committed four-action plans (J211)](notes/results/committed-plans.md),
[stopping on fresh planners (J213)](notes/results/fresh-stops.md),
[ranking candidate questions (J219)](notes/results/rank-queries.md),
[question scorers on fresh worlds (J220)](notes/results/fresh-ranker.md),
[coordinate requests on fresh planner fits (J224)](notes/results/fresh-coordinate.md),
[checking plausible wrong goals (J227)](notes/results/phase-witness.md),
[finding a missing link (J234)](notes/results/missing-link.md),
[querying memory and resuming (J235)](notes/results/query-resume.md),
[checking replies for duplicate destinations (J237)](notes/results/reply-collision.md),
[pairing replies with visual tiles (J238)](notes/results/query-expression.md),
[sharing token scoring across verb positions (J241)](notes/results/shared-router.md),
[following supplied actions across two relations (J243)](notes/results/two-relations.md),
[planning to a goal with learned transitions (J244)](notes/results/goal-rollout.md) and
[keeping separate predecessors in backward search (J247)](notes/results/predecessor-set.md).

The [rollout failures reading note](notes/papers/rollout-failures.md) lists the
paper sections reviewed. Its proposed diagnostic is historical.

## Status

**Round 75 · Gate B remains open.** After [one demonstrated inspection](notes/results/tail-transfer.md),
the controller solved 570/576 shallow pairs and 313/576 deeper pairs.
[Two of three fits](notes/results/retention.md) preserved familiar memory
use to criterion on both machines. Every response had an ordered visual.
The [audit](ideas/10-research-path.md#seventy-five-round-trajectory-audit)
explains why repeated investigation and reliable stopping must pass together.

**Round 70 · Gate B remains open.** The [trajectory audit](ideas/10-research-path.md#seventy-round-trajectory-audit)
separates improvements in action selection from changes to the word interface.
A [two-parameter adapter](notes/results/word-match.md) improved synonym
answers from 465 to 1,331 of 1,728 on new words. Unsupported answers
rose from 8 to 67 across all synonym modes.

[Mixed practice](notes/results/combination.md) brought exact handling of a
withheld conflict after backtracking from 0 to 414/576. Only one fit across
two machines cleared every criterion. [Adding feedback alone](notes/results/feedback-transfer.md)
did not restore the missing behavior. Next we test whether extra time helps
the model stop autonomously.

In round 67, with [synonyms for familiar goals](notes/results/aliases.md),
the aligned controllers solved 571 of 1,728 answerable episodes, down from
1,702 with exact names. They reached the right goal and abstained 667 times.

In the round 66 [combined task](notes/results/composed.md),
all three controllers solved offline revision. Across 1,728 online gap
episodes they solved zero. Every time they reached the gap by the expected
route they abstained instead of reading.

In round 65 one of three frozen controllers
passed the [integrated test](notes/results/integrated.md) with an authored
answer check. All three solved offline revision, and all 102 sampled
runs produced ordered visuals. Two missed memory reliability thresholds.
The [round 65 audit](ideas/10-research-path.md#sixty-five-round-trajectory-audit)
explains why round 66 changed task structure.

### Earlier evidence through round 20

**A small recurrent controller learned to use a preview to choose a route.
Its recovery strategy still depends on which branch it took.** In the
[transfer test](notes/results/gap-transfer.md), teaching refusal on first-branch
gaps produced 768/768 successful pairs on the second branch. Teaching it
on second-branch gaps produced 286/768 on the first. All 482 failures tried
to return without a saved bookmark. The same test graphs repeat across fits.

The [15,694-entry FP32 cell](notes/results/comparison-features.md) uses
7,104 engineered comparison entries and 8,590 learned by imitation.
It chooses every action. The environment supplies landmarks, reliable
previews and transition outcomes. A [longer delay](notes/results/joint-route.md)
exposed memory and decision errors. A [two-bias edit](notes/results/bias-rollout.md)
improved delayed choices but missed the joint gate. At that point the next milestone
was a controller that can revise its plan as available resources change.
See the [twenty-round audit](ideas/10-research-path.md#twenty-round-trajectory-audit).

The earlier planning result from learned transitions uses
[exhaustive search](notes/results/goal-rollout.md). On fresh held-out worlds,
the [Gate A replay (J256)](notes/results/fresh-actions.md) tied hard
conjunction with a directly written first-action rule (all 36,864 queries per
run), while ordinary training from scratch still failed on seed 299 (abstaining
on all 12,288 queries). The [missing-evidence planner](notes/results/plan-gaps.md)
uses a hand-coded decision policy.

**The controller can execute a search procedure written into its weights.**
The [one-shot construction](notes/results/controller-freeze.md) uses 287 nonzero
entries in a 15,694-parameter FP32 network. After a [clock shortcut](notes/results/branch-clock.md)
surfaced, we hid the time, prior action and distinction between save and restore.
The [authored controller](notes/results/blind-control.md) then solved every
mirrored group, tying scripted search. Resetting state after returning cut
return-challenge pair accuracy from 100% to 50%. Resetting every step cut it
to zero. The first pilot ran complete cases first. Reversing order in development
reproduced the decisions.

**Earlier training attempts.** In [18 matched fits](notes/results/learned-choice.md),
none of the 12 policies trained from Glorot or orthogonal initialization passed.
Imitation preserved the authored solution across all three seeds. Adding
prediction gradients damaged it. The simulator still supplies the cursor,
bookmark, move outcomes, goal vectors and action budget. The [expression runner](experiments/control_expression.py)
now pairs actual operations with asynchronously rendered tiles. The
controller has yet to retrieve from external memory in that same loop.
See the [evidence table](ideas/10-research-path.md) for what each test establishes.

The earlier text core and terminal navigator below are separate prototypes.
The terminal demo runs without teacher inference.

| Component | Size | What we measured |
| --- | --- | --- |
| [Text JEPA](notes/results/tiny-core.md) | 1,310,848 parameters, 256-dimensional state, four predictor steps | Combines familiar sentence patterns on unseen triples. Unfamiliar wording and longer chains remain difficult. A teacher-free classifier was competitive. |
| [Chain reasoning](notes/results/stable-messages.md) | 563 additional parameters | On 480 synthetic chains repeated over three seeds, the frozen text reader plus learned messages solved 1,440/1,440 trials. Direct answers solved 931. The experiment supplies endpoints, path length, candidate pairs and a rule encouraging stable composition. [Graph search](notes/results/chain-reader.md) also solves all trials. |
| [Offline navigator](notes/results/offline-bundle.md) | 265,216 fitted matrix entries plus 64 fixed role-code values, 911,516 bytes on disk | 240/240 familiar requests correct and 80/80 unknown inputs refused. The bundle includes 262,144 local association weights, 1,024 transition weights and 2,048 verification weights. |

The [guarded demo](notes/results/guarded-demo.md) streams a visual tile per segment. On a separate fixed set of 330 unfamiliar requests, the [connected experiment](notes/results/opaque-goals.md) answered 130 correctly, including 29 two-step answers, and abstained on 200. No wrong answers occurred on this set. [Packing factual lookups](notes/results/packed-facts.md) preserved those responses. These counts measure retrieval behavior on a development set. They do not establish faster inference or safety against arbitrary corruption.

The open question is whether the core can choose and carry out reasoning steps on unfamiliar inputs with less supplied structure. [Answer search](notes/results/08-2-answer-search.md) has yet to show a benefit over a plain classifier.
