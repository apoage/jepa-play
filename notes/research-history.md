# 10 · From following actions to choosing them

Research direction, 26 December 2026. Evidence snapshot at `2980318` (J252).
See [the knot](../ideas/09-the-knot.md) for the architecture and
[weight-space programming](../ideas/11-weight-space-programming.md) for a construction strategy.
The [round 90 audit](#round-90-trajectory-audit) records progress through J512.

**Earlier milestone.** Preserve reliable stopping and selective reads on familiar
problems while learning to investigate a second mismatch. Require both in
the same frozen fit. Separate default inspection from evidence-sensitive control.

## What we have earned

The historical J252 snapshot contains 235 experiment Python files, 239 test Python files, 232 Markdown
result notes and 15 package Python files. These counts describe the repository.
Several notes reuse the same generators, seeds and fits. Repeating a fit on the
same seeds checks reproducibility and adds no independent worlds.

| Question | Strongest relevant evidence | What remains supplied or unresolved |
|---|---|---|
| Does matching the goal justify answering? | [J414–416](../notes/results/answer-skip.md) removed 24 unsupported answers with an authored comparison and lost no success. | All 26 remaining errors of this kind reached the goal through a swapped reply. |
| Can we extract teacher knowledge cheaply? | [Multi-piece retrieval](../notes/results/multitoken.md) missed both criteria. [Relations](../notes/results/relations.md) tests the association problem. | Keep these as benchmarks for the knowledge source. Factual recall alone cannot pass a planning gate. |
| Can a latent state locate missing information? | [J234](../notes/results/missing-link.md) localized 3,072 gaps. A fixed cosine rule tied it. [J235](../notes/results/query-resume.md) recovered all 3,072 with clean memory. | The grammar, successor structure and maximum depth are known. A request scans keys. |
| Can it trust a reply? | [J237](../notes/results/reply-collision.md) caught every shifted value but accepted 3,072 wrong answers when the false destination avoided a collision. | Without independent evidence a consistent lie can be indistinguishable from truth. Measure detectable conflict separately. |
| Does it express a decision? | [J238](../notes/results/query-expression.md) paired 192 template responses with ordered latent tiles in each run, including a blocked renderer test. | One seed and a different pipeline from the first-action head. |
| Does it understand action effects? | [J241](../notes/results/shared-router.md) transferred to held-out layouts. [J243](../notes/results/two-relations.md) followed both eight-step sequences on 1,536 pairs. | The evaluator provided every action. |
| Is foresight useful? | [J244](../notes/results/goal-rollout.md) reached 14,747/14,747 reachable goals versus 2,842 for greedy choice. [J247](../notes/results/predecessor-set.md) preserved separate alternatives on merged paths. | J244 exhausts 16 plans. J247 supplies reverse search. Goals on a graph are correlated. |
| Can it choose the first action? | [J249](../notes/results/action-values.md) got both feasibility bits right on every query for one fit. Two fits each abstained 12,288 times. [J250](../notes/results/head-init.md) isolated initialization sensitivity on training worlds. [J251](../notes/results/match-sign.md) failed to fix it. | The 256-parameter router and 65-parameter message function sit inside a prescribed recurrence. Even a perfect head would leave control of the loop open. |

[J252](../notes/results/aligned-inputs.md) also failed to stabilize training when
both inputs were aligned at initialization. It evaluated training behavior only.

**Decision.** Preserve the synthetic worlds as a laboratory. Stop using another
perfect supplied-action rollout as the headline measure of reasoning. The early
text JEPA, offline navigator and later routing experiments have separate parameters.
No single parameter count describes the combined goal.

### Evidence since the snapshot

| Evidence | What it establishes | What remains open |
|---|---|---|
| [J253](../notes/results/plan-gaps.md) | Learned transitions and scripted search solved 13,329 goals, flagged 4,541 unknown and rejected 562 unreachable per run. | The search, absence test and response policy were supplied. |
| [J254](../notes/results/authored-rule.md) | A written function with seven nonzero entries tied hard conjunction on all 12,288 first-action sets for development seed 284 in both runs. | The recurrence and pooling were supplied. This rules out a capacity barrier for those fixtures only. See J256 for the fresh test. |
| [J256](../notes/results/fresh-actions.md) | The authored 65-parameter function and its trained copy solved all 36,864 fresh queries per run. Hard conjunction tied. | The ordinary fit failed on seed 299. Gate A establishes representability with supplied recurrence and pooling. |
| [J263](../notes/results/blind-control.md) | A programmed 15,694-parameter controller chose operations and solved every mirrored quartet. Return reset cut pair accuracy to 50% on return challenges. | Scripted search tied it. The environment supplied a bookmark and cursor. The first run used fixed presentation order, disclosed in the report. |
| [J267](../notes/results/learned-choice.md) | No Glorot or orthogonal fit passed. Authored starts retained the procedure with imitation alone. Joint prediction damaged it on all three seeds. | Predicting an observed vector is a limited auxiliary. Internal search learned from examples and successful learned transfer remain open. |

### Ten-round trajectory audit

The [first five rounds](../notes/results/controller-freeze.md) established a
shared cell and removed an observable clock shortcut. The next five supplied
[causal demonstrations](../experiments/control_traces.py) (J264), tested the
frozen circuit (J263), isolated [prediction gradients](../experiments/fit_control.py)
(J265), built [same-graph goal reversals](../experiments/goal_twins.py) (J266)
and ran J267. Reviews, reading and repetitions add no independent trials.

**At J267, Gate B remained open for learning.** The model now chooses the next operation.
The designer still supplied the successful procedure. On longer branches the
unchanged authored policy solved all goal reversals. Training from scratch
reproduced 96.7–99.6% of demonstrated actions yet failed the autonomous gate.
The training-only 1,248-parameter head predicted the next cursor vector.
Unseen random identities limit this objective. The result cannot settle
whether a learned latent target would help.

**Decision at J267.** Replay training worlds and locate the first departure from
the script. Separate harmless route changes from failed stopping, goal matching
and lost phase information. If training behavior already fails, fix the
demonstration or optimization problem before changing capacity. If it succeeds,
test whether the representation transfers across new identities. Keep Gate C
open until this same frozen cell handles retrieval, gaps and ordered expression.


### After the audit · learned control with a constructed comparison

[J271](../notes/results/first-divergence.md) localized 2,256 of 2,381
training failures to continuing past the goal. The [J272 package step](../jepa_play/recurrent.py)
matched the original on all 25 checkpoints in synthetic parity checks.
[J273](../notes/results/comparison-features.md) then passed the bounded
Gate B test with fixed coordinate differences and 8,590 learned parameters.
The model chose its operations and stopped on new identities and longer paths.
The comparison and demonstration policy were supplied. A fixed branch order
can still solve this task. [J276](../notes/results/interior-stop.md) then showed that the same
weights stopped at interior goals on 96 fresh graphs, even with a
continuation available. The scripted traversal also passed.

[J274](../experiments/control_expression.py) attaches asynchronous tiles
to actual operations. The [learned replay](../demos/learned-operations.html)
uses J273 seed 1801. The [authored replay](../demos/operation-viewer.html)
uses the direct construction. Gate C still needs memory operations and
conflict handling within that same core.

Use FP32 as the reference. Start near 16K parameters if it helps isolate control.
16M, 250M and eventually 2B are hypotheses. First compare structure, predictive
training, consolidation and computation time at fixed capacity. Check retention
alongside transfer. Keep one-shot authorship, construction with feedback, and
gradient training separate. A scripted success cannot establish emergence.

### Twenty-round trajectory audit

Rounds 11–15 established [goal-sensitive stopping](../notes/results/interior-stop.md)
and asynchronous expression of the recurrent state. Rounds 16–20 tested
whether the model could select a route and recover from a failed action.
All used the same cell size. The jointly trained and transfer fits have
different weights. **Gate B remains open.**

| Round | Evidence | Decision |
| --- | --- | --- |
| 16 · [J280](../notes/results/joint-route.md) | All three fits used remembered previews at familiar delays. One passed both a longer delay and earlier stopping. | Test a matched delay change. |
| 17 · [J282](../notes/results/retained-evidence.md) | Relative preferences survived wrong choices, but two fits had too few errors for the gate. | Inconclusive. Test a real intervention. |
| 18 · [J283](../notes/results/bias-rollout.md) | Two calibrated action biases recovered 33 long-delay groups and hurt familiar behavior. | Reject this feedback-assisted edit. |
| 19 · [J285](../notes/results/preview-gaps.md) | The original joint fits abstained on 146/1,536 missing previews and attempted 942 invalid returns. | Test whether recovery can transfer across branches. |
| 20 · [J286](../notes/results/gap-transfer.md) | At matched initial weights and training budgets, transfer reached 768/768 pairs in one direction and 286/768 in reverse. | The bidirectional gate failed. Preserve the direction of each result. |

**Learned.** The 8,590 trainable entries support selecting, returning and
stopping across these synthetic tasks. The 7,104 fixed entries expose
signed coordinate differences. Demonstrations specify target operations.
The harness supplies the goal, cursor, bookmarks, previews, conventional
landmarks and outcomes. Scripts solve these tasks. The policy runs one
recurrent step per action with no runtime search or teacher.

**Unresolved.** All 482 reverse-transfer failures attempted RETURN without
a bookmark. Earlier examples paired first-side failure with a return.
This suggests a shortcut. It does not show whether bookmark availability
is represented or whether an action readout ignores it. The
[A²-JEPA reading](../notes/papers/action-dynamics.md) motivates distinguishing
learning consequences from selecting useful operations.

**Next milestone.** Vary whether a resource is available independently
of route and goal. Compare matched histories with the same final observation
but different valid recovery actions. Require the same weights to act,
revise or abstain and retain earlier skills. Compare with a one-bit script,
a memory reset and a fixed action. Count invalid operations and all reads.
A transfer pass would justify connecting a real optional memory operation
to the same controller. Retrieval and expression still need joint validation
with disconnected, misleading and conflicting memory. Parameter scaling,
general reasoning and emergent coordination remain hypotheses.

### Twenty-five-round trajectory audit

**What the model controls.** The [15,727-parameter controller](../notes/results/memory-control.md)
can choose a route, request a missing link, inspect a reply and stop with
the same frozen weights across memory conditions. It learned from scripted
demonstrations. We supplied 7,104 frozen comparison entries, tagged observations,
a seven-action vocabulary, the simulator and the memory service. During rollout
the model selects each action. The service supplies evidence and the evaluator
scores the resulting trajectory. Neither general language nor independent
discovery of the operations has been demonstrated.

**Where control breaks.** One extra delay exposed unsupported answers.
On [67 selected pairs](../notes/results/natural-errors.md) a wrong turn led
to plausible evidence and the model never corrected itself. A simple history
check separated all pairs. In a [separate probe](../notes/results/intent-probe.md)
the intended route was readable on 62/62 pairs before the fork and 37/62
before answering. That drop leaves open whether the route was lost or became
harder to decode. [Changing the action weights](../notes/results/route-edit.md)
recovered only three groups and left 21 unsupported answers.

**Decision after round 25.** [Training the state to predict both outcomes](../notes/results/future-choice.md)
cut unsupported answers from 27 to four on the same evaluation, but the
longer-delay group changes by initialization were +2, −8 and +11. Keep
Gate B open. Park this discarded prediction head and the earlier readout
edit. A lower training loss is insufficient evidence of reliable control.

**Next milestone.** Test whether the same small recurrent state can keep
an intention through a distraction and replace it when evidence changes.
Require both behaviors on unfamiliar sequences with the same final observation.
Compare with a one-bit script, always keeping the first cue and always copying
the last. Separate any authored persistence from learned decisions about
when to update. A transfer pass should survive reconnection to the existing
memory task. A single frozen controller that combines reliable revision with
retrieval and asynchronous expression remains an open goal.

### Thirty-round trajectory audit

**What changed since round 20.** The controller now has seven operations,
including an explicit read, in 15,727 FP32 entries. We author and freeze
7,104 comparison entries. The simulator still supplies the available
operations, landmarks, cursor and memory service. The learned policy
decides which action to try. The [round 25 audit](#twenty-five-round-trajectory-audit)
covers the first memory experiments and the failed attempts to improve
action selection with a readout edit or a discarded outcome predictor.

**Construction and learning give different answers.** The
[authored bit](../notes/results/regenerative-bit.md) kept and replaced a
value perfectly across 21,728 steps. The command was recognizable by
magnitude and a script tied the circuit. In the [learned revision task](../notes/results/revision-choice.md),
a reply could reverse a plan. The same reply demanded opposite decisions
under opposite previews. One fit sometimes combined the cues correctly,
but all three failed the autonomous gate.

**Where to intervene.** On [training histories](../notes/results/fork-audit.md)
the controllers followed every action up to the fork. With the correct
history supplied they solved 0, 0 and 241 of 256 complete quartets.
[Slower initial updates](../notes/results/gate-prior.md) changed that
to 0, 2 and 256. We parked this initialization without spending the
fresh evaluation set. These are repeated measurements on shared worlds.
Neither more parameters nor longer retention has been shown necessary.

**Round 30 · Reuse remains unresolved.** In the [two-update audit](../notes/results/two-updates.md)
every fit failed all 128 fresh double groups. Even with one reply,
inserting two neutral observations took fit 2503 from 121 to 1 complete
fork groups out of 128. No group in any fit passed both controls. The
diagnostic cannot separate composition from sensitivity to delay or
changes in the sequence. The harness delivered replies unconditionally.

**Next milestone.** Establish a stable revision operation at fixed size.
Compare an authored recurrent update with learned control on the same
observations, removing the privileged scalar command from round 26.
Require reliable acquisition across fits and retention over matched
delays before testing repeated updates. Then let the controller request
distinct evidence, revise or abstain and stop in live rollouts. Count
unnecessary reads and unsupported answers. Keep memory and asynchronous
expression attached to the same frozen policy for the eventual joint test.
The present controller imitates actions. Learning a predictive world model
that chooses how to investigate remains open.

### Thirty-five-round trajectory audit

**What the cell can represent.** A [written policy](../notes/results/authored-revision.md)
matched a one-bit script on 4,608 live episodes. This establishes that
15,727 FP32 entries suffice for that rule. A script ties it and the
weights encode the solution directly.

**What training retained.** [Transferring the plan update](../notes/results/plan-transplant.md)
improved complete groups from 24 to 426 of 576 relative to the aligned
control. All fits still gave unsupported answers. [Swapping the plan](../notes/results/plan-swap.md)
reversed choices consistently enough in just one fit. [Freezing the
operation](../notes/results/protect-operation.md) reduced unsupported
answers from 260 to 148 but increased read-count errors from 137 to 304.
We parked that intervention. The evidence supports a useful starting
point for training. A common learned implementation remains unproven.

**Round 35 · Choosing to check again.** In [live repeated retrieval](../notes/results/live-updates.md)
the written controller and script passed 128/128 groups. The learned
fits passed 46, 115 and 0. Fit 2502 refused before making 102 required
second reads. The simulator still supplies the keys, landmarks and
operation semantics. The model decides whether to use the next key.

**Gate B stays open.** Compare mixed-depth practice with a timing control
at fixed size and training budget. Test both reuse and retention. A pass
would justify testing transfer to a new layout, with branch choice,
return and stopping still under the controller. The integrated memory
and expression test remains downstream.

### Forty-round trajectory audit

**Retention remains fragile.** [Mixed-depth practice](../notes/results/depth-practice.md)
gained 79 repeated-query groups but lost 96 single-query groups and added
1,426 unsupported answers. We parked this approach.

**Learned choice and reuse.** The 15,727-entry FP32 cell includes 7,104 frozen
comparison entries and 8,623 trainable entries. All three [single-request
fits](../notes/results/sensor-choice.md) made 1,536/1,536 correct choices.
On a [second request](../notes/results/probe-pair.md) each repeated the first
choice even when the answer changed. [Practicing across the boundary](../notes/results/boundary-practice.md)
restored 3,062 of 3,072 switches across three new fits. Training state and
gradient continuity changed together. The simulator still set both decision times.

**Timing failed.** In [round 40](../notes/results/echo-timing.md) the core
chose whether to advance or inspect on every frame. All three new fits
missed every case at the unseen middle delay. A comparison script solved
all 128 joint groups. The environment supplied the echo convention and
made packet presence a direct signal of useful action.

**Gate B remains open.** Hold the decision time fixed and vary only the
last observation. Test whether the frozen fits distinguish a repeat from
a new frame and separately rank the correct side. If the side survives,
prioritize learning a reusable comparison across time. Otherwise address
state interference first. Require timing and reuse in one frozen controller
before claiming progress toward integrated memory and expression.

### Forty-five-round trajectory audit

**What moved into the model.** The 15,727-entry cell can now decide on
each frame whether to advance or inspect in one synthetic request.
[Matched observations](../notes/results/echo-pairs.md) localized an
earlier failure to timing. A [written comparison](../notes/results/echo-circuit.md)
then solved all 2,048 ordinary episodes. [Learning 260 entries](../notes/results/echo-plastic.md)
for timing and readout matched that result in three fits. All failed
every deliberate partial match. The comparator sees only 14 coordinates.

**What still comes from us.** We designed the frame store, signed
differences, side memory and packet convention. The simulator makes
the useful action produce a packet. An equality script solves even the
partial matches. When we [trained the side update too](../notes/results/echo-latch.md),
all six fits got the timing right and always chose the same side.
The 293 trainable entries include one ineffective slot in the control.

**Where retention breaks.** The [frozen probe](../notes/results/latch-probe.md)
read the correct side from the first state in every case. At the longest
delay the designated coordinate tied across opposite sides in 762 of
768 connected pairs. No final probe passed a joint group. The harness
provided the observation times and labels for calibration.

**Gate B remains open.** Stop probing. Change the initialization of
the side update gate while keeping all 293 slots trainable and the same
packet objective. Require the model to act on ordinary cases without
a probe. A pass earns a test of two requests under continuous state.
The milestone remains one controller that handles timing, retention and
revision together. Expanding the knowledge store would not fix this failure.

### Fifty-round trajectory audit

The last ten rounds tested two different controllers with the same
15,727-entry FP32 layout. They do not form one trained model. The first
decides when to inspect and which side to remember. The second follows
a written tree search and has to start again after a terminal decision.

| Round | What happened | What the harness or author supplied |
| --- | --- | --- |
| [41](../notes/results/echo-pairs.md) | The correct side ranked first even when every fit advanced past the echo. | A frozen probe measured the preference at a specified step. |
| [42](../notes/results/echo-circuit.md) | The written circuit solved 2,048 ordinary cases and failed all 512 partial matches. | It compares only 14 coordinates of consecutive frames. |
| [43](../notes/results/echo-plastic.md) | All three fits learned timing and readout on ordinary cases with 260 trainable entries. | The comparator and side memory were written. |
| [44](../notes/results/echo-latch.md) | With 293 entries trainable, every fit always chose the same side. | Expanding the trained subset exposed a retention failure. |
| [45](../notes/results/latch-probe.md) | The initial side was readable, then tied on 762 of 768 longest opposite-side pairs. | The diagnostic inspected one designated coordinate. |
| [46](../notes/results/gate-start.md) | Two starting values helped, but the three fits completed 128, 38 and 128 groups out of 128. | The structured start failed the reliability criterion. |
| [47](../notes/results/echo-rearm.md) | One written connection recovered all 4,096 switches of side. | The next request arrived immediately after a correct inspection. |
| [48](../notes/results/rearm-fit.md) | Training 32 inputs recovered all 8,192 pairs in each fit. Blocking timing cost 2,048 switches. | Both inspection times and both action outcomes were given in training. |
| [49](../notes/results/branch-rearm.md) | A new written transition solved 1,536 paired searches. Reset after return cut this to 192. | The simulator supplied bookmarks and the next tree. The author supplied search order, comparison and restart wiring. |
| [50](../notes/results/resume-fit.md) | All three 33-entry detectors recovered 1,536/1,536 pairs from single-tree training. Initial and shuffled controls solved 288 each. | Supervised terminal labels and written restart outputs. Nine training vectors cover every noninitial detector input. |

**Trajectory decision.** Stop tuning the written search machine. The
round 50 result earns a joint test of branch choice and resumption. It
does not show that the learned component generalizes to a new decision
state. The architecture compressed new observations into familiar symbols.
This is useful for execution but makes the benchmark weak evidence for
general learning.

**Next test.** Return to the learned seven-action cell with 7,104 frozen
comparison entries and 8,623 trainable entries. Make one frozen fit choose
a route from a remembered cue, answer or abstain and then handle another
request. Hold out history combinations. Compare continuous practice with
reset training, fixed routes, a script and a nearest-neighbor policy on
training states. Count exact overlap and distances to training states.
A positive distance alone could be noise. Require correct decisions on
paired changes of evidence and measure the cost of erasing memory.

**What stays open.** Gate B needs learned control across unfamiliar
problems. Gate C still needs that same core with missing, misleading
and contradictory memory and asynchronous visual expression. There is
no evidence yet for emergent organization or a minimum model size.
The 16M and 250M hypotheses and 2B ambition remain untested here.


### Fifty-five-round trajectory audit

**What the core learned.** [Continuous practice](../notes/results/chain-preview.md)
produced decisions on new recurrent states, but long sequences exposed
unsafe answers. [Matched replay](../notes/results/chain-effects.md)
located most first errors during distractors.
[Stability training](../notes/results/chain-stability.md) improved longer-pair
accuracy by 11–13 percentage points over plain imitation at 15,727 parameters,
8,623 trainable. In [revision worlds](../notes/results/revise.md) the same
training method let new fits save, inspect, return and choose the other side.
Resetting memory after return cut efficient success from 575–576 to 377–384
of 576. That supports a role for recurrent state in choosing the next action.

**What did not transfer.** [Frozen transfer](../notes/results/absence.md)
changed which edge was missing. The stable fits immediately abstained
after a tentative miss on 378–384 of 384 changed cases. None demonstrated
exhaustive search on a two-miss problem. Round 54 established backtracking
after a wrong landing. It did not establish that the policy knows when
the available evidence justifies stopping.

**What we supplied.** Demonstrations, aligned comparison features,
training-only distractor indices, the fork landmark, restricted outcomes,
bookmark mechanics and budgets all came from the harness. A fixed-left
exhaustive script solved the entire transfer set. These are supervised
control results. They leave predictive JEPA learning, emergence and
the single-core memory and expression milestone open.

**Next decision.** Keep Gate B open. Test whether a model shown that
a first miss can require another inspection composes that behavior with
abstention after exhaustion. Hold out consecutive misses for one training
condition and explicitly teach them in a matched control. Require retention
of early answers and backtracking in the same frozen fits. The result
should determine whether to prioritize training coverage or a reusable
representation of evidence. No parameter increase is justified yet.

### Sixty-round trajectory audit

**Decision.** Gate B remains open. The strongest advance since round 50 is
that the same supervised recurrent weights choose when to backtrack, read
or stop across two tagged synthetic tasks. The model still begins each
episode with its initial state. The evidence does not establish a general
reasoner, autonomous discovery of operations or reliable verification.

| Rounds | What changed | What the comparison tells us |
|---|---|---|
| 51–53 | [Stability loss](../notes/results/chain-stability.md) on neutral frames | Training can reduce drift under longer delays. The harness tells the loss which frames are neutral. |
| 54–55 | [Offline revision](../notes/results/revise.md) followed by [missing-route transfer](../notes/results/absence.md) | Backtracking after a wrong landing transferred poorly when the first route was missing. |
| 56–57 | [Coverage](../notes/results/evidence.md) and [state supervision](../notes/results/attempts.md) | Two identity fits passed both tasks. Tracking identity gained at most one immediate stop in 192 over counting distinct attempts. Park this narrow benchmark. |
| 58 | [Joint controller](../notes/results/joint-control.md) | Two stable fits achieved 576/576 offline. Every fit gave unsupported answers on memory episodes. All 2,049 sampled visual segments matched detached latents. |
| 59 | [Intervention](../notes/results/route-repair.md) on those same 32 worlds | Supplying actions through the fork converted 51 of 90 unsupported cases to successes. Of 42 residual unsupported answers, 39 involved no READ. The controller still needs to check when to answer. |
| 60 | [Fixed answer comparison](../notes/results/answer-skip.md) on 32 fresh worlds | Full successes rose from 15,090 to 15,099 across six fits. A constant penalty gave 12,319. Four fits still gave unsupported answers. |

**Direction.** Stop adjusting the answer penalty. A correct endpoint can
hide an earlier mistake. Test whether prior choices change the decision
when current evidence is identical. A forced history can diagnose that
capacity. Only unassisted execution can establish autonomous recovery.

**Accounting.** The joint checkpoint has 15,727 FP32 entries, 7,104 frozen
and 8,623 trained by imitation with or without a stability term. A script
solves both tasks. The environment supplies a bookmark, fork landmark, two
branches, a memory availability signal, exact lookup and a reply mapping.
The policy selects unmasked actions. It does not construct its own query
keys. Expression uses operation templates and asynchronous latent tiles.
A blocked or misleading store remains a separate test from expression.
The 16M and 250M working hypotheses remain untested here. These results
give no size threshold.

### Sixty-five-round trajectory audit

**Decision.** Park optimization of the two familiar task layouts. Preserve
the same frozen controllers, failure cases and replay machinery. Gate B
remains open. One fit can meet an integration criterion on familiar
structures. That does not establish a transferable reasoning procedure.

| Round | Evidence | What it changes |
|---|---|---|
| [61](../notes/results/history-pair.md) | Only 1/2,304 pairs correct with forced routes. Opposite actions could produce identical complete observations. | Check what the policy can observe before blaming retention. |
| [62](../notes/results/feedback.md) | Giving previous inspection feedback raised correct pairs from 28 to 1,098 of 1,152 but lowered free memory success. | Keep forced and autonomous decisions separate. |
| [63](../notes/results/coordinate-view.md) | Signed coordinate augmentation improved free memory success against both controls at fixed size. | Representation matters. The archived and identity final weights still differ for unresolved reasons. |
| [64](../notes/results/dense-view.md) | Re-encoding changed 65 of 8,064 routes after augmentation and 1,177 without. Six of seven unsupported answers after augmentation occurred offline. | Consistency can preserve a bad decision. |
| [65](../notes/results/integrated.md) | The authored comparison removed five unsupported answers but gained one memory success. All 102 sampled streams passed. | Keep the integration test. Stop tuning the answer penalty. |

**Accounting.** The 8,623 supervised entries update state and choose
actions alongside 7,104 fixed comparison entries. The final comparison
adds 64 fixed connections. Neither the operations nor the training
demonstrations emerged. Python provides the task cues, branch dynamics,
bookmark, exact lookup, operation text and renderer. One set of weights
per fit works across both tasks, with a reset between episodes. No teacher
runs. Evidence for language reasoning, self-directed internal computation
and general query formulation remains absent from these tests.

**What would change the architecture?** Give a frozen policy a new
combination of familiar operations within a single episode. Check whether
it revises when evidence changes and whether a fixed script that ignores
the change can match it. Distinguish unavailable information from a
failure to use available information. Require unassisted success before
claiming transfer. A failure would motivate training for composition at
the same size before any scaling claim.

### Seventy-round trajectory audit

**Decision.** Gate B remains open. Keep the 15,727-entry controller and
test stopping before increasing capacity. A fixed-size training change
improved composition. It did not establish reliable independent search.

| Round | Demonstrated | Limit |
|---|---|---|
| [66](../notes/results/composed.md) | Offline revision stayed intact. | Zero of 1,728 online gaps solved when revision and lookup shared one trajectory. |
| [67](../notes/results/aliases.md) | Nearest projected cosine found 30/32 synonyms. | Answerable success fell from 1,702 to 571 of 1,728. |
| [68](../notes/results/feedback-transfer.md) | Feedback changed the route. | All 162 online recoveries skipped backtracking. Efficient offline revision fell to 17/1,728. |
| [69](../notes/results/combination.md) | Mixed practice improved exact withheld conflict routes from zero to 414/576 locally and 493/576 on RO02. | Only one of six fits passed. Training diverged between machines on the same worlds. |
| [70](../notes/results/word-match.md) | Two learned scalars improved synonym answers on fresh words from 465 to 1,331 of 1,728. | Unsupported answers rose from 8 to 67. A hard threshold solved more and made more errors. |

**Accounting.** Round 69 retrained 8,623 entries by imitation alongside
7,104 frozen comparisons and used 64 fixed answer-penalty connections at
evaluation. Python supplies the demonstrations, landmarks, memory lookup,
bookmark, deadline and seven operations. Weights choose each action. A
script solves the same problems. Round 70 used older frozen J425 fits and
a separate adapter with authored interpolation. The two results cannot
be combined into a claim about a single checkpoint. Round 65 remains
the last joint expression check. General language, independent subgoal
formation and transfer to new task families remain unresolved.

**Next decision.** In 150 of 162 local mixed failures the route was exact
through the conflicting evidence. The policy then used the last action to
continue. Compare four extra actions on fresh worlds with a rule that
abstains at timeout. If extra computation fails, test whether the recurrent
state retains the evidence needed to stop. Park single-candidate word
interpolation. Preserve both alternatives in future connector tests.

### Seventy-five-round trajectory audit

**Gate B remains open.** More time [rescued 150 local timeouts](../notes/results/extra-time.md).
Forced refusal tied every recovery. With a [hidden continuation](../notes/results/hidden-tail.md)
where refusal can lose a goal, the frozen mixed fits solved just 20/576
shallow and 18/576 deep pairs. [One demonstrated inspection](../notes/results/tail-transfer.md)
raised pair success from zero under taught refusal to 570/576 shallow
and 313/576 deep. An observation-based script solves the task.

The same 15,727 entries include 8,623 supervised parameters and 7,104
fixed comparisons. The learned policy chooses its trajectory from seven
actions, with landmarks, feedback, lookup semantics and an authored
answer penalty supplied. [State substitution](../notes/results/tail-cross.md)
rescued 185/185 missed decisions in one fit. Reset worked equally well.
This leaves the contents of useful memory unresolved.

[Retention](../notes/results/retention.md) exposed a second constraint.
Seed 2903 stumbled on clean lookups and read unnecessarily on both
machines. Every response had a visual, with text labels and rendering
provided by code. Aggregate accuracy can conceal regressions. Keep both
tasks as joint tests before claiming reusable control. A transferable
self-directed procedure across unfamiliar problems remains a hypothesis.

## Three gates in order

### A · Establish a reliable action primitive

Use the [J249 harness](../experiments/action_values.py) before designing a new
16K model. Keep the graph encoder, recurrence, outputs and horizon fixed. Write
the 65 parameters of the scalar function directly to approximate the conjunction
of a key match and downstream feasibility. Compare against a hard conjunction,
the original learned head and a trained copy of the authored initialization.
The construction must see no held-out labels. Keep direct construction and
subsequent training scores separate.

First replay existing fixtures as development checks. Then preregister fresh
worlds and initializations, fit all arms before testing and retain J249's thresholds
per seed and graph type. Require at least 95% exact action sets, 95% valid choices
on reachable goals and each forced side, at most 1% unreachable acceptance and
the original 20-point advantage over the original controls. Report the hard
conjunction separately. If it ties, use it as the simple reference.

This tests whether the representation and recurrence can carry the decision.
If the hard rule fails, inspect the features before spending more fits. If only
training fails, keep the working rule as a baseline for B. Close the current
initialization investigation under the three-negative rule. A diagnosis on
training data is not a new held-out failure.

### B · Give the core control of the loop

Use the paired branch worlds in [Idea 11](../ideas/11-weight-space-programming.md).
Freeze the allowed operations, compute budget, paired scoring and seed split
before scoring. Include cases requiring a return, an early finish or abstention.
Compare authored, learned and authored-then-trained policies against fixed routes
and scripted search. Reserve a fresh set for any later redesign.

The evaluator may execute a requested operation. It may never choose a branch,
schedule a return or signal the correct stopping time. Log state, operation,
budget and outcome. Count all candidate evaluations and store scans. Replay
counterfactual pairs to test whether a changed observation changes the plan.
A learned policy must beat the fixed route at equal budget and retain the benefit
on unfamiliar layouts before we claim transfer. A programmed solution establishes
implementability only.

### C · Connect memory and expression to those same decisions

Freeze one checkpoint and one set of prompts. Vary memory availability within
each prompt. Include complete cases, answerable gaps, absent keys, conflicting
independent witnesses and undetectable substitutions. Report each separately.
Require zero calls on complete cases, correct recovery on clean gaps, a refusal
when evidence is insufficient, and no silent acceptance of visible contradictions.
For uncheckable replies report the trust assumption and error rate.

Feed every response segment, including refusals, to the existing asynchronous
[expression interface](../jepa_play/expression.py). Verify ordered identity,
complete coverage and text progress with rendering blocked. Measure latency
against the same checkpoint with rendering disabled. Then repeat with unfamiliar
wording and entity bindings. Expand specialist adapters only after the same
policy survives that test.

## Research governance

**The model owns the computational trajectory.** Attribute every decision to the
core, an authored circuit or the harness. Label measured outcomes, learned and
engineered components, hypotheses and unresolved questions separately.

Before each experiment record the capability, uncertainty, architectural
decision the result could change, supplied computation, simplest control and
a useful independent parallel question. Declare success and leakage checks
before scoring. Keep failures. After every five landed research rounds audit
progress toward control. Every ten refresh this accounting and the
[HTML roadmap](../roadmap.html) with model sizes, evidence, limitations,
negative results and the next milestone. Count research rounds after J254,
excluding repeats, reviews and documentation.

Agent availability, GPU availability and experimental independence are three separate scheduling constraints. Manage them independently.

## Parallel work

Start with two independent lanes. Use three to five when resources, quotas
and useful work permit. Give each a pinned baseline, distinct brief, worktree,
output directory and explicit file ownership. Log machine, allocation,
dependencies and status. Wait for duplicates, conflicts, dependencies or a
required synchronization point. Keep one lead per checkout.

| Lane | Responsibility | Isolation |
|---|---|---|
| A | Learned control and predictive training | Exclusive leased GPU per training job |
| B | Direct construction and analysis | Freeze before examples or feedback |
| C | Independent paired worlds, scoring and adversarial evaluation | Withhold evaluation worlds from policy authors |
| D | Replication and alternative architectures | Separate device or serialized lease |
| E | Literature, documentation and shared interfaces | Separate files and bounded CPU |

Independent fits may overlap on separate physical GPUs only under supported
exclusive leases. Respect serialized managers. Follow [machine rules](../AGENTS.md)
and the remote house rules. Use RO02 for eligible evaluation and larger work.
On Terminus monitor memory and load, aim below 15, bound Git and numerical
threads and run one full CPU suite at a time. Verify handbacks independently,
including cross-family review for scored results and reusable code.

## Refactor by reuse

Keep published experiment modules and reports at their existing paths. New code
should start with a small policy contract shared by the authored and learned arms.
Pass observations, state and remaining budget in. Return a proposed operation,
updated state and optional request. Keep simulator truth and scoring in the harness.
Check both arms against the same fixtures before moving shared code into
`jepa_play/`. Preserve old entry points and reproduce archived decisions before
switching consumers. Avoid a directory-wide move while rounds are active.

At each milestone update this evidence table and the [HTML roadmap](../roadmap.html).
For each follow-up name the decision its result could change. Park diagnostics
that cannot change the next gate.

## Eighty-round trajectory audit

The key distinction is whether the controller can use a plan and revise
it on its own. Each fit still has 15,727 parameter entries and carries
32 FP32 values. These experiments use synthetic environments.

| Round | What changed | What the evidence supports |
| --- | --- | --- |
| [76](../notes/results/persistence.md) | Added a persistence loss during training | All 2,880 inspection episodes succeeded per machine. Four of six fits also met familiar memory requirements. |
| [77](../notes/results/state-carry.md) | Transplanted an entire state between worlds | Both choices followed the donor in 188/192 distinct groups on each machine. Python selected the donor and timing. |
| [78](../notes/results/choice-edit.md) | Applied a difference from other worlds | Branch edits preserved lookup in 766/768 cases on each machine. Lookup edits preserved branch in 765 and 764. A two-bit control suffices. |
| [79](../notes/results/revisit.md) | Allowed an extra edge after the first mismatch | Every fit returned immediately and missed all 96 hidden branch goals. The 75% terminal score concealed zero complete groups. |
| [80](../notes/results/investigate.md) | Taught investigation and removed the persistence term | All fits solved all short groups. At delay 6 they solved 88/96 and 90/96. No fit passed all requirements. |

**Decision.** Keep Gate B open. The same weights can now investigate,
return, retrieve and abstain within one episode. Identical observations
require different decisions. Supervision supplies the policy examples
and a script remains sufficient. The evidence supports use of history.
It leaves spontaneous exploration and general planning unresolved.

**Next milestone.** Hold the world fixed while changing only waiting
time. Check whether extra neutral observations cause the early returns
and whether a simple delay-invariant control removes them. Preserve the
established memory tests and check expression on the same weights.
Do this before adding capacity or another training objective.

## Eighty-five-round trajectory audit

The [waiting control](../notes/results/matched-wait.md) and subsequent
stability comparison kept the focus on recurrent control. The
[disconnection test](../notes/results/disconnect.md) exposed a more
basic failure. With retrieval unavailable, J480 skipped local exploration.
The [paired replay](../notes/results/prefix-collision.md) showed why
perfect adherence to both exact routes is impossible given identical
histories. This conclusion concerns those routes only.

[Changing demonstrations](../notes/results/unified-demonstrations.md)
at the same 15,727 entries transferred inspection to offline hits.
Complete groups rose from zero to 351/384 and 359/384. The model
chose its actions, with a fixed comparison penalizing ANSWER and
a simulator providing observations, bookmarks and lookup. A script
still suffices. Invalid reads, unsupported answers and missed deadlines
block adoption. Keep Gate B open and retain J480 as the comparison.

Next isolate the shared policy step and require identical trajectories.
Then test whether perceived resource limits can guide investigation.
Vary the available time within tasks and hold out combinations so a
deadline cannot simply name the task. Require evidence safety and
retention alongside progress on unfamiliar cases.

## Round 90 trajectory audit

**Learned control.** The seven-action controller still uses 15,727 FP32
entries, 8,623 trainable and 7,104 frozen, with 64 fixed penalty connections.
Across rounds 81–85, repeated waits exposed premature returns. Rollout
stability met absolute criteria but missed the required advantage over
doubling. Better coverage did not give one fit all the required skills.

**Harness and transfer.** In round 86 a scripted opposite-first search
succeeded without copying the original route. Supervised imitation then
reached 375/384 offline groups locally and 377/384 on RO02, with premature
abstentions and uneven evidence handling. The search strategy came from
the demonstrations. No fit passed the combined gate.

**Negative evidence.** [Constant offsets](../notes/results/action-bias.md)
cannot satisfy all recorded constraints for seed 2902. A
[state edit](../notes/results/side-transfer.md) flipped 766/768 and 765/768
within tasks. Across tasks the positive edit flipped 413/768 and 419/768.
A transferable branch code remains unproven. Keep the recurrent interface.

**Integrated engineering.** [Frozen replay](../notes/results/stream-replay.md)
matched all 12,782 actions and tiles across six fits. Python supplies the
world, comparison scaffolding, access to memory, limits, labels and renderer.
The [viewer](../demos/route-viewer.html) includes a failure from the same
weights as its successes. Gate B stays open and Gate C partial.

**Next decision.** Can a single fit change investigation depth when the
value of another observation changes? Hold out combinations of costs
and evidence, compare fixed stopping rules and a scripted reference,
and require memory safety and retention. Prefer this over additional
edits to frozen action scores. Autonomous discovery remains a hypothesis.

## Round 95 trajectory audit

The clearest progress since round 90 is a decision the model now makes
during inference. It can pay to inspect another item or stop. On both
machines, seed 2901 beat every fixed inspection depth at all four tested
prices. Only two of six fits did so. The strategy came from supervised
labels for every possible prefix. Python supplied the task, payoff, input
channels and optimal actions during training. During evaluation the cell
chose each next action from all seven logits.

- **Learned and measured.** [Active inspection](../notes/results/active-probe.md)
  changed only 48 entries of the 15,727-entry controller. All six fits
  retained the sampled earlier routes and visual segments. This test did
  not stream visuals during the new inspection episodes.
- **Hand-engineered.** [Counting](../notes/results/authored-count.md)
  succeeded on all 4,064 finite cases with replacement weights. The
  [channel repair](../notes/results/channel-replay.md) preserved both
  earlier behaviors by separating inputs after the [first update](../notes/results/input-probe.md)
  overwrote live feedback. Round 94 started from J500 independently.
  No single checkpoint has demonstrated all these skills together.
- **Unresolved.** The [clock test](../notes/results/clock-witness.md)
  found different decisions after different histories at equal depth
  and current input. The two selected fits beat the best reactive rule
  with a perfect clock in seven of eight comparisons. The joint gate
  failed. The new prices also preserved the optimal action labels.
  Reliable transfer to new decision rules remains open.

**Next architectural decision.** Test whether prediction can reduce the
number of labeled decisions needed by a single controller. A correct
prediction of the next independent random bit cannot teach useful search.
Use a domain with predictable action consequences. Compare equal budgets
and identical held-out decisions, include an action-shuffled control,
and keep an explicit learning signal for selection. Check retention and
expression on the same fit. Avoid further tuning on the four known prices.

## Parallel track · LLM initialization

Opened 27 December 2026 alongside cognitive control. See the [transfer reading](../notes/papers/knot-extraction.md) and [export audit](../notes/extraction-feasibility.md). Connect [distillation](../ideas/01-distil-llm-embeddings-into-jepa.md), [external knowledge](../ideas/08-map-and-giant.md), [the Knot](../ideas/09-the-knot.md) and [weight construction](../ideas/11-weight-space-programming.md). The decision is whether inherited structure makes one small recurrent controller learn faster and choose better actions. The main control experiments continue independently.

**Evidence boundary.** [Glimmer](../notes/results/glimmer.md) supplied selected frozen token rows without running its transformer. Similarity is evidence of geometry. Recovering a known fact is evidence of knowledge access. Neither alone establishes transfer of an operation. [Plato’s Key v1](https://arxiv.org/html/2612.33762v1), sections 4.1–4.2 and appendix B, tests contextual state translation between existing models. Its 256-component comparison projects back to full recipient width. The paper does not establish an initialization advantage for our 32-coordinate recurrent state.

| Question | Required comparison | Disqualifying shortcut |
|---|---|---|
| Does token geometry help? | Frozen-row initialization versus shuffled identities and spectrum-matched random features | The treatment alone sees teacher vectors at test time |
| Did a fact transfer? | New entities and counterfactual worlds that contradict familiar associations | Entity overlap or untouched access to a fact table |
| Did an operation transfer? | Apply a fixed extracted map to new inputs and interventions, compare with matched random, shuffled pairs and an authored rule | Scoring only similarity or reconstruction of training examples |
| Can the cell reuse it? | Compare one application and repeated applications at new depths, with equal inference budgets | Python chooses the operation sequence |
| Does initialization help control? | Blind live decisions with teacher and store disconnected, followed by matched memory conditions | Improvement only in a readout, training loss or retrieval |

**Comparison contract.** Use the same architecture, deployed parameter count, trainable mask, observation interface, examples, label budget, update count and paired seeds. Include random, conventional structured, authored, semantic and transformation initializations. Evaluate zero-update behavior separately. Cross initialization with the same predictive training where meaningful. Include identity shuffles, matched random controls and a simple non-neural baseline. Label any unavailable arm explicitly. Never substitute embedding similarity for an extracted transition. Freeze maps and splits before scoring. Count teacher acquisition, alignment examples and offline computation separately from core training. Count every deployed projection, cache and external table. Standalone inference gets no teacher calls or external memory.

**Admission to the main core.** Predeclare per-round margins for learning curves, convergence, unfamiliar compositions, autonomous planning and repeated-step stability. Require a gain against the strongest matched control, no new unsupported answers and retention checks on the same fit. Measure gap recognition, disconnected operation and paired clean, missing, misleading and contradictory memory. Verify expression coverage and keep gradients from decoders and specialists isolated. Reject claims beyond the tested gates. A useful static map can remain external even if initialization fails.

## Round 100 trajectory audit

**The next bottleneck is using evidence after the goal changes from unknown to known.** The 15,727-entry controller has 32 recurrent coordinates, 7,104 frozen comparison entries and 8,623 other entries. No new controller weights landed in rounds 96–100. The two tracks measured different prerequisites for a single working Knot.

- **Demonstrated under intervention.** With the goal hidden, Python forced both branches. A [linear probe](../notes/results/late-goal.md) recovered their destination contrast at the short delay in six fits. A [delay-specific probe](../notes/results/delay-decode.md) recovered 159–179 of 256 strict pairs at the longer delay. All six missed the gate. The previews already contain the target information. A copy buffer is a serious baseline.
- **Live learned policy.** With no forced moves, [revealing the goal late](../notes/results/late-live.md) broke all six short-delay fits on complete groups. Each solved 32/32 with early goals and 0/32 with late goals. At the longer delay the early comparison failed in one fit. Removing goals entirely produced 272 unsupported answers in 768 long-delay cases. The aligned answer penalty alone cannot guarantee safety.
- **External geometry.** [Projected Glimmer codes](../notes/results/lexical-projection.md) retained a lexical distinction on 25/25 familiar pairs. Supplying test codes costs external information. When [only spellings](../notes/results/spelling-probe.md) were available, Glimmer initialization lost to spelling PCA by 0.91 pairs on average. Reject this mapping. The experiment leaves open whether an actual teacher operation can transfer.
- **Hand-engineered and rejected.** Exact enumeration ruled out the proposed [exchangeable evidence configuration](../notes/results/exchangeable-gate.md) before training. The proposed prices failed to separate strategies. This preflight does not count as a neural round.

**Next decision.** Compare supervised delayed-goal learning with and without a gradient from a predictive training head. Require useful live action, early retention and explicit abstention on missing goals. The experiment supplies expert trajectories and cannot establish discovery of the policy through prediction alone. Recheck retrieval modes and expression before claiming integration. In parallel, require an independently identified source of contextual transformations and test its causal effect before attempting recurrent reuse.

## Round 110 trajectory audit

Rounds 101–110 tested delayed-goal control and MiniLM donor screens while keeping **Gate B open** and **Gate C partial**. No autonomous planning, visual coverage, retrieval retention or Knot transfer claim follows from these runs.

| Round | Evidence | Authorship / state & parameters | Outcome |
| --- | --- | --- | --- |
| 101 · [J559](../notes/results/inverse-meaning.md) | Inverse relation pooling | Frozen MiniLM readout, 0 trained | Rejected. 0/16 inverse at embedding and all 6 contextual layers; 16/16 repeat sanity. |
| 102 · [J555–557](../notes/results/reveal-fit.md) | Delayed-goal reveal fit | 15,727 base (7,104 frozen) + discarded 32×32 head | Rejected auxiliary. Delay 1 late: joint 7/192 vs detached 15/192; early 142 vs 192. |
| 103 · [J563–564](../notes/results/fork-locus.md) | Post hoc fork locus | Same checkpoints, diagnostic only | All 633 failed late episodes at delay 1 first diverged at decision 4 (fork): 627 wrong side, 6 abstained. |
| 104 · [J569](../notes/results/sense-operation.md) | Ambiguous noun context | Frozen MiniLM readout, 0 trained | Rejected. Final layer 11/12 vs direct cue 10/12 (gain 1 < required 3). |
| 105 · [J570](../notes/results/vector-cell.md) | Shared vector write | 16,074 params (7,104 frozen) vs 15,727 dense | Do not promote. Late delay 1: vector 1/192, dense 7/192, scramble 2/192. Delay 3: all 0/192. |
| 106 · [contrast cell](../notes/results/contrast-cell.md) | Authored preview memory | 15,727 base, 0 new learned; state 32→67 FP32 (+35 fixed) | Engineered witness passes. 96/96 late groups per device and delay (384/384). Erased 4/384, reversed 0/384. |
| 107 · [binding head](../notes/results/binding-head.md) | Single MiniLM head screen | Frozen MiniLM, 72 heads screened | Parked. 0/72 solved any of 8 calibration groups. Tie rule L0 H0: 0/16 test groups, 64/128 rows (tied controls). |
| 108 · [learned write](../notes/results/learned-write.md) | Supervised scalar writer | 15,727 frozen base + 33 trainable + 32 fixed zeros (64-dim state) | Pass with fixed read rule. 378/384 late groups across both devices; constant/erased/reversed each 0. |
| 109 · [Learned readout](../notes/results/learned-read.md) | Action control from similarity | 231 trainable, 16,023 stored values including initial state | 384/384 late groups vs 4 shuffled, 0 reversed and 0 erased. |
| 110 · [Timing transfer](../notes/results/shifted-start.md) | Frozen controller | Same 16,023 values | Late groups fell from 381/384 to 1/384. |

**Recurrent state versus parameter size.** The base policy keeps 15,727 FP32 entries (7,104 frozen comparisons). The authored contrast cell (round 106) adds **0** learned weights but extends the recurrent state from 32 to 67 FP32 values (35 extra fixed initial values) for three phase pulses and a 32-vector preview contrast. The learned writer (round 108) replaces those pulses with a **33-parameter** supervised affine projection (32 weights + bias) over the previous base state, keeping all 15,727 base values frozen and adding 32 fixed zeros for a 64-dimensional initial state. By contrast, the shared vector cell (round 105) raised total parameters to 16,074 without solving delayed control.

**Learned versus fixed computation (round 108).** Training only the 33-parameter scalar writer on valid-step action cross-entropy (no timing targets, seeds 584000–584063, delays 1 and 2) reached 31, 31, 32/32 late groups at delay 1 and 31, 32, 32/32 at delay 3 on both RTX 3090 and CMP 170HX (378/384 total; early 96/96 per device and delay; 0 unsupported answers or timeouts; all absent-goal checks passed). Constant, erased and reversed controls each solved 0 late groups. However, the **supplied read rule** still dots the accumulated vector with the goal, multiplies by 128 and a fixed landmark gate, and adds opposite bonuses to the branch logits. The detached visual latent excludes the accumulator, and expression and retrieval retention were not tested.

**Direct single-head failure versus unknown Glimmer transfer.** Round 107 rejects the tested single-head routing rule in MiniLM on the tested templates (0/72 heads passed calibration), but cannot rule out multi-head or distributed computation. It leaves **Glimmer transfer unknown**: the [extraction feasibility audit](../notes/extraction-feasibility.md#6-glimmer-operator-access-on-27-december-2026) confirmed that the Q4_K model directory remains on RO02, while a pinned GGUF reader/dequantizer is unavailable in the checked environments. Keep MiniLM separate from Glimmer.

**Learned readout.** The writer remained frozen in round 109. The supplied dot product modulates a learned correction to all seven logits. No explicit fork gate or branch bonus is needed at inference. The test worlds repeat across fits.

**Trajectory decision.** Moving one neutral observation ahead of the start marker broke delayed choice. The canonical run also produced eight unsupported answers. Keep Knot-GRC-16K as the public supervised reference and require memory safety and expression retention before promoting a successor. Group totals include repeated worlds across seeds and devices.

**Parallel delivery.** Test an action-conditioned recurrent JEPA against a supervised decision on identical histories now, while Gate B remains open. The first deliverable is a predicted destination for each supplied action and a choice from a late goal. The harness executes the approach and continuations. Compare the 63,824 active predictive parameters with the 16K live reference separately. Consider 256K and 1M only against measured bottlenecks. The next integration gate is a live controller making its own decisions with memory on and off.

## Rounds 111–117 trajectory audit

**Decision.** **Do not promote any predictive successor.** Keep **Knot-GRC-16K** as the public supervised reference, **Gate B open**, and **Gate C partial**. Across rounds 111–117, a recurrent JEPA learned action-conditioned destination prediction and drove late-goal fork choice inside a live seven-action controller, yet every integrated memory gate failed. No autonomous planning, invented continuations, general language transfer, or Knot extraction claim follows from these runs.

### Learned versus supplied capabilities (rounds 111–117)

- **Learned JEPA representation (rounds 111–112).** Online encoder (`4,256` FP32), width-112 GRU (`48,720`), and action-conditioned predictor (`10,848`) total **`63,824` active online FP32 entries** plus **`4,256` EMA target entries** (decay `0.99`). Stored checkpoints also hold an unused `4,706`-entry supervised comparison head (`68,530` online + `4,256` EMA stored). Trained with latent MSE + `0.1 × SIGReg` (32 directions), FP32 highest, Adam `0.001`, 1,500 steps, batch 128, seeds `11–13`. No correct-action labels or goals were given in training.
- **Supervised readout & state-recovery heads (rounds 113–117).** Zero-initialized additive logit maps (`231` entries in round 113; `462` entries in round 115) and a ridge-regression state residual (`2,304` entries in round 117) were fitted to scripted demonstrations.
- **Authored / harness-supplied computation.** Python still supplies the approach schedule, goal visibility schedule, fixed landmarks, discrete seven-action vocabulary, two fixed continuations, exact memory lookup, and deadline. Round 113 supplies the goal-distance contrast scaled by raw goal norm; rounds 115–117 add an authored `previous-goal-visible` bit and gating rule that forces corrections to zero when the goal is continuously visible; round 117 also supplies paired early-vs-late base states during offline ridge fitting.

| Round | Evidence | Architecture / active FP32 params | Outcome & attribution |
| --- | --- | --- | --- |
| 111 · [predictive-choice](../notes/results/predictive-choice.md) | Recurrent JEPA on late-goal choice | `63,824` active + `4,256` EMA vs `57,682` supervised | **384/384** strict groups per device (RTX 3090 & CMP 170HX) vs **373/384** supervised. Effective ranks ≥ `10.49` target / `10.39` predicted. **Limit:** leaves copy previews; a copy rule solves this task. |
| 112 · [mixed-destinations](../notes/results/mixed-destinations.md) | Transformed outcome `0.8 roll(a,11) + 0.6 roll(b,18)` | Same `63,824` + `4,256` EMA vs `57,682` supervised | **384/384** match & choice per device vs raw copy (`9` match, `5` choice). Counterfactual partner swap: **32/32** in all 4 cells per device. **Failed stronger claim:** authored same-side rotation also scored **32/32** (0-group margin vs required 15). |
| 113 · [live-predictor](../notes/results/live-predictor.md) | Live 7-action policy (J570 base + J598 pred + J612 map) | **`84,038` active** (`15,727` base + `63,824` pred + `4,256` EMA + `231` readout; 144-dim state) | **384/384** late groups, **383/384** early, **1,536/1,536** absent-goal abstentions. **Gate failed:** 1 early timeout on CMP 170HX (`2902`, seed `613001`, delay 3, order 0, goal 1). Reversed/erased/shuffled late dropped to `0`–`12/96`. |
| 114 · [predictor-memory](../notes/results/predictor-memory.md) | Connected 7-mode memory replay (617000–617015) | Same `84,038` active vs zeroed `231`-entry map | **Do not promote.** Normal: `2,007/4,032` RTX (`70` unsupported, `760` timeouts, `415` invalid, `147` complete reads) and `2,061/4,032` CMP (`28`, `833`, `568`, `44`). Zero map: `2,815/4,032` RTX (`41` unsupp.) and `2,860/4,032` CMP (`20` unsupp.). Visual sample: `61/61` tiles emitted. |
| 115 · [visibility-control](../notes/results/visibility-control.md) | Authored visibility bit (J464 base + J598 pred + J621 map) | **`84,269` active** (`+462` map; 145-dim state) | **Both gates failed.** Preserved all `4,032` memory sequences per device (`1,343, 1,344, 1,328 / 1,344`; `2903` < 99%). Late d1 fit `2903`: **3/32** (`16` timeouts per device). Reversed/erased: **0/32**. |
| 116 · [joint-goal-memory](../notes/results/joint-goal-memory.md) | Late goal + 7-mode memory in one episode | Live (`84,038`) & visibility (`84,269`), frozen | **Neither family passed.** Visibility got **384/384** correct late forks per device, yet **0/32** strict clean late groups (early: `31, 32, 30 / 32`). Late overall: live `269–400 / 896` (`0–74` unsupp.); visibility `437–738 / 896` (`0–10` unsupp.). Visual sample: live `66`, visibility `63` RTX / `61` CMP tiles. |
| 117 · [state-recovery](../notes/results/state-recovery.md) | Ridge residual on 32 base coords at reveal | **`86,573` active** (`+2,304` ridge weights; 145-dim state) | **Failed gate.** Strict clean late groups improved: `2902` reached **20/32** RTX and **18/32** CMP (vs `1/32` no-correction, `2` and `1` shuffled); `2901` **3/32**, `2903` **2/32**. Reversed/erased **0/32**; exact early parity (`2,688/2,688`); `0` unsupported/timeouts. Invalid episodes (`2901`: 5, `2902`: 1) and complete-mode reads (`2903`: 7). |

### Extraction & donor limitations

As audited in [extraction-feasibility.md](../notes/extraction-feasibility.md), the local `.data/glimmer-tokens/` export holds only uncontextualized `token_embd.weight` rows (`1,484 × 6,656` FP32, `371` entries), with **no** model hash, layer index, quantization type, contextual hidden states, or transformation pairs, and `353/1,484` subword token IDs are shared across entries. A Q4_K Glimmer directory remains on RO02, but no pinned GGUF reader/dequantizer is present in the checked environments. Accordingly, Glimmer transformation transfer remains **unavailable / unverified**, separate from the rejected MiniLM probes (rounds 101, 104, 107).

### Next milestone

At round 117 the proposal was to train the recurrent controller and predictive readout **together** on complete early and late memory trajectories so the state after a delayed fork stays aligned with downstream retrieval, abstention, and stopping. Require the same frozen checkpoint to pass both early and late 7-mode memory gates with zero unsupported answers, zero complete-mode reads, zero timeouts, and ordered visual coverage before revisiting parameter scaling (256K / 1M). Keep `Knot-GRC-16K` as the public supervised reference.

## Round 120 trajectory audit

**Controller delivery.** [Joint fine-tuning](../notes/results/joint-timing.md) updated 9,085 of 84,269 active entries. Two fits solved every early and late episode. The third gave an unsupported early answer and made unnecessary reads on complete routes. On each machine the three frozen fits then solved 2,688/2,688 late trials and withheld answers on 2,688/2,688 absent-goal trials across 16 fresh worlds. The [visual replay](../demos/knot-goal-retention.html) shows operation labels and ordered tiles from one fit. The simulator still supplies memory responses, the visibility signal is authored and the renderer is external. The early safety failure keeps the flagship unchanged.

**Predictive branch.** [Scaling](../notes/results/predictive-scaling.md) gave identical strict counts on the two devices. All three sizes passed at 128 worlds, none at 32. Both the scaling and compression criteria failed. The 63,824-entry JEPA achieved 384/384 choices at 128 worlds versus 318/384 for supervised choice. These are supplied two-action problems. We have no evidence here that larger models can plan autonomously or that an LLM supplied transferable transformations.

**Decision.** Keep the 16K supervised reference. Test whether predictive distillation improves low-data learning and whether repeated observations disrupt smaller recurrent states. Require safe retrieval and abstention across unfamiliar goal arrival times on a single frozen controller before promotion.

## Rounds 121–124 trajectory audit

Rounds 121–124 tested three standalone predictive hypotheses and one controller timing intervention. **No model promotion.** Keep `Knot-GRC-16K` as the public supervised reference, Gate B open, and Gate C partial. No external teacher or memory runs during standalone inference.

### Attribution & sizes

- **Standalone predictive branch (rounds 121, 122, 124).** Same online encoder, GRU, and action-conditioned predictor with a `4,256`-entry EMA target. Tested sizes from [round 120](../notes/results/predictive-scaling.md): width 38 (`16,094` active entries), width 112 (`63,824` active entries), and width 256 (`250,880` active entries). Python supplies the approach, two action candidates, goal comparison, and wait duration. No action labels or goals appear in JEPA training.
- **Controller branch (round 123).** Starts from the [round 118](../notes/results/joint-timing.md) `84,269`-entry controller (`9,085` updated entries, `7,104` frozen comparison entries, authored `previous-goal-visible` bit, and external memory simulator). The learned policy chooses unmasked actions.
- **Extraction limits.** Unchanged from [extraction-feasibility.md](../notes/extraction-feasibility.md): local `.data/glimmer-tokens/` holds only uncontextualized `token_embd.weight` rows (`1,484 × 6,656` FP32, `371` entries, `353/1,484` shared subword IDs, no provenance manifest or transformation pairs). No pinned GGUF reader/dequantizer is installed for the RO02 Q4_K directory, so Glimmer transformation transfer remains **unavailable / unverified**, separate from rejected MiniLM probes (rounds 101, 104, 107).

### Held-out results (RTX 3090 & CMP 170HX)

| Round | Hypothesis / size | Held-out outcome | Status & failure mode |
| --- | --- | --- | --- |
| 121 · [predictive-distillation](../notes/results/predictive-distillation.md) | Wider width-256 donor Gram-matrix distillation into width-38 (`16,094`) student on 32 worlds | Strict choices out of 384 (fits 11–13, identical on both devices): plain **30** (`13, 12, 5`), aligned **30** (`17, 7, 6`), shuffled **39** (`20, 12, 7`), frozen donor **382** (`128, 127, 127`; matches `128, 127, 124`). | **No gain / rejected.** Donor fit 13 matched `28/32` at delay 1 displaced (below 29). Aligned changes vs plain were `+4, −5, +1`; all three lost to shuffled. |
| 122 · [predictive-wait](../notes/results/predictive-wait.md) | Eight extra repeated neutral observations on frozen round 120 models (128 worlds) | Delay-3 strict groups out of 192 (before → after, identical on both devices): width 38 (`16,094`) match `187 → 159`, choice `191 → 170`, sup. `164 → 111`; width 112 (`63,824`) match `192 → 175`, choice `192 → 183`, sup. `170 → 52`; width 256 (`250,880`) match `192 → 187`, choice `192 → 187`, sup. `173 → 32`. | **Width 112 smallest passing.** Width 38 missed the extended gate (last fit matched `39/64`). Measures repeated neutral observations only; novel distractors and self-directed waiting remain open. |
| 123 · [goal-arrival](../notes/results/goal-arrival.md) | Intermediate goal-arrival schedules on `84,269`-entry controller (`9,085` updated; 4 epochs on 7,168 rows vs 8 on 3,584) | Intermediate violations (reference → trained RTX / CMP): fit 2901 `250 → 71 / 71`, 2902 `168 → 104 / 106`, 2903 `80 → 139 / 139`; total **`498 → 314 / 316`**. Safe absent-goal abstentions (out of `2,688`): reference `2,688 / 2,688` vs trained **`2,148 / 2,168`** (`2901`: `836/836`, `2902`: `416/436`, `2903`: `896/896`). | **Do not promote.** Original timing gate failed, fit 2903 regressed, and fits 2901–2902 lost reliable abstention when no goal appeared. Even with `896/896` at step 2, step 4 solved only `201/448`. |
| 124 · [wait-training](../notes/results/wait-training.md) | Two extra neutral observations in delay-2 training for width-38 (`16,094`) JEPA + `4,256` EMA | Delay-3 strict groups out of 192 (original → augmented, identical on both devices): original history match `192 → 187`, choice `192 → 191` (sup. `167 → 166`); repeat match `152 → 181`, choice **`167 → 188`** (`+21`; sup. `110 → 157`); alternate match `158 → 181`, choice **`173 → 189`** (`+16`; sup. `111 → 155`). | **Passed standalone gate.** Lost 1 choice out of 384 standard tests. Adds recurrent compute per batch, no new parameters or worlds. Still uses repeated/alternating neutral vectors only. |

## Round 130 audit

**The compact controller uses 36,539 active FP32 values and 71 recurrent values.** Its base policy has 15,727 entries, the JEPA predictor 16,094, the EMA target 4,256 and the learned readout 462. The public supervised reference remains Knot-GRC-16K. No promotion. Gate B remains open and Gate C partial.

| Round | Demonstration | Limit |
| --- | --- | --- |
| [125](../notes/results/absence-training.md) | Negative demonstrations restored safe abstention on missing goals. | Intermediate goal timing still failed. |
| [126](../notes/results/novel-wait.md) | The standalone predictor solved 192/192 strict groups after unfamiliar distractors per device. | Fixed choice task with supplied alternatives. |
| [127](../notes/results/consult-gate.md) | Learned gates solved 94/96 delayed groups against 85 for constant gates and zero for erased contrast. | Required margin and safety missed. |
| [128](../notes/results/compact-live.md) | Both compact swaps preserved all 96 delayed groups from the 84,269-entry system. | The same fit missed 45 early episodes in each arm. |
| [129](../notes/results/breadth-live.md) | Four times the training worlds at 448 updates reduced failures from 74 to 45. | One fit tied and one still gave unsupported answers. |
| [130](../notes/results/peak-fit.md) | Safe absence on all 2,688 trials per device. | Both objectives yielded 40 failures on this fresh split. |

The supervised controller selects actions. The predictor learned destination estimates. The simulator supplies possible branches, timing and evidence. A hand-written switch prevents the prediction from directly changing logits on continuously visible goals. Changing loss weights did not restore safety. Park this tuning branch.

**Next decision.** Test an additional 231-entry connection from prediction to action on the frozen compact controller. Compare against an equally sized state-only correction and the unchanged policy. Require fewer early errors without late or safety regressions. A gain would support using predictive evidence in control. Autonomous generation of alternatives, robust language transfer and integrated expression remain open.

## Round 140 trajectory audit

The flagship remains Knot-GRC-16K. The challengers reuse the compact controller with additional memory or change what the JEPA predicts in a separate training experiment.

| Round | Intervention | Cost | Evidence |
| --- | --- | --- | --- |
| [131](../notes/results/visible-bridge.md) | Predictive readout | 36,770 active | Predictions recovered eight early decisions. The state-only control recovered none. |
| [132](../notes/results/feedback-bridge.md) | Working memory update | 36,770 active | Two fewer delayed failures came with two more early failures. |
| [133](../notes/results/goal-pulse.md) | Brief goals | 36,539 active | The compact policy made no branch inspection in 1,536 brief-goal trials. |
| [134](../notes/results/goal-register.md) | Remembered goals | 36,604 active | A learned exposure gate recovered 725/768 corrections. Always exposing the register solved 268. |
| [135](../notes/results/checkpoint-panel.md) | Retention | 32, 71 or 103 state values | The register passed 61/64 correction groups but lost 33 early successes. |
| [136](../notes/results/name-choice.md) | Paired training targets | Widths 38, 112 and 256 | Frozen JEPA fits solved 0–6/92 exact groups. Direct cosine solved 92. |
| [137](../notes/results/protected-memory.md) | Visible goals bypass memory | 36,604 active | Restored ordinary actions in fit 2902. Corrections fell from 64 to 21 strict groups on the same seeds. |
| [138](../notes/results/single-target.md) | Individual training targets | 18 paired objective runs | All nine JEPA fits reached 92/92 exact, tying cosine. Alternate spellings scored 16–46 against a threshold of 69. |
| [139](../notes/results/shadow-memory.md) | Goal withheld from second state | 36,539 active, 174 state values | Recovered 123/256 changes but passed zero strict groups. |
| [140](../notes/results/dual-memory.md) | Two goal-aware states | 36,604 active, 175 state values | Fit 2902 kept all 5,376 ordinary action sequences and solved 255/256 visible changes on the first panel. All 256 hidden replacements led to unsupported answers. No fit passed every gate on fresh replication. |

The learned components include the predictive readout, 65 exposure weights and the action-conditioned destination predictors. We supplied the latest-goal register, switch logic, candidate actions, graph and reveal schedule. The dual controller uses two recurrent updates per observation. Parameter sharing saves storage, while both updates still cost computation. No teacher runs at inference.

The [replay builder](../demos/goal_correction.py) illustrates development examples with the original register. The [frozen panel](../experiments/checkpoint_panel.py) tests actual decisions across evidence conditions. Before changing the flagship, test unfamiliar correction times, multiple revisions and cases where the agent has already taken an irreversible step. Keep erased changes separate because identical observations cannot reveal a hidden change.

## Round 150 trajectory audit

**The predictor remembers which observation a command saved. It still cannot reliably decide whether to act on a match.** Keep Knot-GRC-16K as the flagship and keep the two experimental systems separate.

| Round | What changed | Decision |
|---|---|---|
| [141](../notes/results/change-time.md) | Shifted correction time | A single carried goal fell from 64/64 to zero. Timing remains part of the task. |
| [142](../notes/results/alias-dual.md) | Swapped in the synonym predictor | One more late synonym answer cost two exact answers. Retain the original. |
| [143](../notes/results/route-memory.md) | Five learned switching weights | Brief correction passed 64/64. Sustained correction passed zero. Reject the router. |
| [144](../notes/results/mixed-signals.md) | Trained both durations | At tick two each duration passed 62/64. A constant matched the combined 124/128. |
| [145](../notes/results/revision-memory.md) | Combined revision and evidence in a live rollout | 434/448 groups, 12 omitted reads and seven timeouts. Keep the demo, withhold promotion. |
| [146](../notes/results/form-transfer.md) | Trained 212,992 spelling projector values | At most 46/92 alternate groups against 92/92 with raw cosine. Park this projector. |
| [147](../notes/results/single-control.md) | Compared 103 and 175 recurrent values | Fewer recurrent values saved only 72 stored entries and lost ordinary successes. |
| [148](../notes/results/return-prediction.md) | Trained a 16,222-value action-conditioned JEPA | All nine cells passed 64/64 on encoded destination discrimination. An explicit register also solved it. |
| [149](../notes/results/return-choice.md) | Added a learned decision over a frozen forecast and query | 20,511 stored values including the query encoder. 148 unsupported returns on single-save histories. |
| [150](../notes/results/bookmark-transfer.md) | Changed only the observation interface for those frozen weights | At best 9/23 exact and 1/23 alternate groups on historical Glimmer names. Reject transfer. |

**Ownership.** The dual controller can revise a route and read within a single run, using an authored change rule. The independent JEPA challenger forecasts a destination from commands and makes one learned choice. Python supplies the command history, question and decision point. Neither result demonstrates autonomous investigation. Offline name exports remain an external cost.

**Next decision.** Test whether learning when to write while preserving the original coordinates improves reliable memory on unfamiliar inputs. Require fresh overwrites and the same frozen weights across observation types. Treat an engineered copy pathway as scaffolding. Follow with model-selected writes before claiming autonomous memory control. Stop tuning the spelling adapter and correction timing.

## Round 160 trajectory audit

**The model now decides whether to seek corroboration.** The 12,808-value
controller made 23,040 secondary requests per fit instead of 36,864 for an
always-check policy. Both answered or refused correctly on all 20,736
supported episodes. The threshold script matched the learned trajectories.
When a primary source supplied an unmarked wrong sign, the model trusted it
every time. The 15,727-value public reference remains separate.

| Rounds | Demonstration | Boundary |
| --- | --- | --- |
| [151](../notes/results/write-gate.md)–[154](../notes/results/label-stream.md) | A learned 33-value matching rule transferred between reading and writing and ran on literal labels. | Soft bookmark preservation failed. Duplicate keys remain ambiguous. |
| [155](../notes/results/selective-inspection.md)–[157](../notes/results/live-inspect.md) | A 12,737-value recurrent policy inspected and compared two signs or refused on absence. Frozen replay used zero lookups offline. | Python supplied conflict detection. No general offline problem solving follows. |
| [158](../notes/results/effect-inspection.md) | Masking unpredictable fields in a stopped-target JEPA preserved the safety floor at 500 updates. | Failed the incremental gate. Pure imitation was already at ceiling. |
| [159](../notes/results/corroborate.md)–[160](../notes/results/verified-store.md) | The six-action policy learned to verify provisional replies and revise the decision after a second read. Two real vector stores and ordered text and visual traces work. | Python supplies reliability magnitude, lookup keys and grading. The 30 visual checks are development examples. Missing primary and backtracking retention across checkpoints remain open. |

**Release decision.** Keep Knot-GRC-16K as the graph controller. The
five-action inspection candidate reproduced all 13,824 archived episodes
after export of just its 12,737 active values. The six-action challenger is
a different fit. Do not combine their capabilities on one card. The
84,269-entry round 118 family needs a complete inference bundle, provenance
and licence clearance. Choosing 2901 would not resolve 2903's failure.

**Teacher branch.** The local Glimmer export is static. A donor must first
answer paired binding questions with changed evidence and reversed queries.
No generative operation transfer has been demonstrated. Keep the donor
disconnected at inference. Compare matched student-only, random, shuffled,
authored and extracted initialization with retention tests before attributing
any gain to reusable computation.

**Next decision.** Stop chasing inspection accuracy on marked synthetic
replies. Test whether a frozen model can use evidence history when source
reliability is uncertain and retain missing-primary refusal. Treat identical
observations with different hidden truth as an information limit. Give the
model an actionable alternative or let it abstain. Prioritize a competent
teacher and a working candidate over another delay sweep.

## Round 165 trajectory audit

The [six-action controller](../notes/results/history-control.md) now uses remembered disagreement to decide whether to request corroboration. The same 12,808 active parameters retain the earlier checks for missing primary readings. A reset destroys the gain. The harness still supplies the reliability protocol, addresses and opportunities to act. A script ties it, and unmarked corruption still defeats every fit.

[Greater width](../notes/results/retention-scale.md) did not buy the proposed reduction in training worlds. [Forecasting a report](../notes/results/effect-choice.md) did not improve the choice against matched controls. Stop using small gains on already saturated verification tests to choose the architecture. Test whether a learned change of state can be applied repeatedly under new bindings, with direct construction and supervised comparisons.

[Neither dense teacher](../notes/results/donor-screen.md) met the paired agreement gate. We have no evidence of an operation transferred into Knot. Keep donor competence, causal intervention and student gains separate. The immediate deliverable is an inspectable frozen controller that handles user-supplied records. The next control decision is which earlier reports apply when several subjects are interleaved.

## Round 170 trajectory audit

**Delivered.** The [12,808-parameter history controller](../notes/results/history-control.md) uses earlier disagreement to choose when to check evidence. The [named-record replay](../notes/results/record-transfer.md) shows its text and latent tiles on new labels. Python supplies the record structure. Invisible corruption still defeats the policy. The 15,727-entry public reference remains separate.

**What changed the architecture.** A [63,634-parameter challenger](../notes/results/keyed-history.md) completed zero of 64 groups under new report orderings at every delay. Reading [predicted effects](../notes/results/forecast-choice.md) directly also introduced premature answers. Keep the smaller verification policy. Test explicit actor binding independently of width.

**Learned primitive.** The [exchange predictor](../notes/results/role-operator.md) uses 4,337 active values and stores 8,593 with its target encoder. It tracked ownership and supported one-step choices across all 5,760 repeated evaluations. The harness assigned slots, supplied the actions and searched candidates. An authored operator tied both scores. Continuous prediction failed the error limit in 16 of 45 cells, so the component cannot yet be trusted for extended rollouts.

**External knowledge.** Neither dense teacher qualified on [agreement](../notes/results/donor-screen.md) or [ownership](../notes/results/exchange-screen.md). No teacher operation reached the model. The next milestone is a single frozen predictor and controller that keeps the objects distinct, chooses a sequence and stops on a new goal without a simulator searching moves. Keep teacher qualification independent.

## Round 175 trajectory audit

The [4,435-value planner](../notes/results/exchange-plan.md) now chooses each exchange and STOP without a simulator searching actions. A learned continuous prediction becomes reliable [discrete transport](../notes/results/role-stability.md) through an authored sender choice. The controller still depends on a complete desired order, slot addressing, four cosine features and supervised training. It has no evidence advantage over a hand-written permutation algorithm.

[Four-slot supervision](../notes/results/four-slots.md) improved all three fits at larger sizes within the same parameter budget. A timeout and two sub-threshold cells keep the gate open. [Learning from observed actions](../notes/results/recorded-moves.md) produced new wrong stops. Retire that unfiltered training recipe. Keep the supervised challenger and its offline replay separate from the public reference.

[Alternate names](../notes/results/reference-words.md) exposed unsupported stops despite good performance with exact identities. Test whether an address reader can use the original semantic evidence and decline requests for absent objects. Count decisions supplied by the guard separately. The next architectural priority is to transfer selective updating into the controller that verifies live reports, where increasing width failed. No single checkpoint combines the planner and that controller.

## Round 180 trajectory audit

**Demonstrated.** The 4,435-value exchange planner chooses moves and STOP in its own predicted state. It transfers from four slots to five. A separate 12,810-value controller [filters interleaved reports](../notes/results/selective-reports.md), verifies a conflicting record and abstains, with one visual per action. Both work without a teacher. These are separate experimental checkpoints. The released flagship is unchanged.

**Learned and supplied.** A recurrent [prediction-based controller](../notes/results/predicted-exchanges.md) trained with one sampled exchange per problem solves every five-slot goal in three fits. The harness supplies the target, comparison features, discrepancy measure, legal pairs and discrete transport. A programmed score comes close. All fits time out on some sixteen-slot goals. Keep the supervised four-slot head for integration. The report controller learned a threshold on supplied key similarity. A scripted threshold ties it. [Raw matching](../notes/results/raw-reports.md) introduced unsafe early answers. Retain the scalar gate for now.

**Extraction.** The [goal reader](../notes/results/reference-reader.md) can reject requests containing unknown objects but still admits some of them. [Three frozen token tables](../notes/results/static-address.md) increased refusal of valid goals. Retire this fixed reader and table combination. The experiment tested lexical compatibility. No teacher operation entered either model.

**Next decision.** Test whether the same planner can notice that a chosen action failed, request evidence only when needed and revise its plan. Count missed changes and unnecessary reads. Keep one-step donor competence, causal extraction and standalone student gains as separate gates.

## Round 185 trajectory audit

The planner can now [reject its predicted state after a failed move](../notes/results/undo-move.md) using 64 new weights, bringing the active count to 4,499. On 1,686 missed actions per fit it kept the old state and chose again correctly. An identity comparison tied it. The model still receives two possible states and a sensor reading after every move. Previous efforts to [learn when to check](../notes/results/distortion-fit.md) led to checking every time. Selective investigation remains open.

The [Qwen outcome test](../notes/results/exchange-outcomes.md) and [Mamba cue test](../notes/results/mamba-cues.md) both stopped before held-out evaluation. No donor computation entered Knot. A single decoded answer or localized intervention would still leave the [ordered process](../notes/papers/mamba-trajectory.md) unproven.

**Architectural decision.** Keep the learned exchange dynamics. Test whether the same planner can use correction more than once, handle a changed goal and infer an unexpected outcome without being offered two alternatives. Preserve a deterministic geometric control. Keep the planner and the report controller separate until a frozen integrated checkpoint retains both capabilities.

## Round 190 trajectory audit

The [4,499-value planner](../notes/results/replan.md) combined goal revision and two corrections in one rollout. Its learned comparison tied an identity rule. The harness still supplies the timing and location of the readings and the two possible outcomes. [An unrequested exchange](../notes/results/route-recovery.md) exposes the missing third possibility. The [authored 65-value sensor](../notes/results/initialized-repair.md) reached every goal but corrupted one internal update. [Competing source estimates](../notes/results/competitive-repair.md) learned to discount unreliable channels, yet still produced wrong stops. Park sensor variants. The next planner should be able to request new evidence when no forecast is credible.

The [frozen flagship replay](../notes/capabilities/2026-12-30.md) matched the old seed exactly and reproduced the late-goal problem on a wider panel. All 168 early goals succeeded. Fourteen late cases received unsupported answers. Neither that public controller nor the separate planners earn a promotion.

The [Mamba screen](../notes/results/mamba-cues.md) failed calibration. [Both dense teachers](../notes/results/dense-cues.md) qualified for intervention on the same binding task. The next decision is whether ordered changes matter beyond a single update. Require stronger evidence before transferring anything to a small recurrent student. Replaying a trajectory, inheriting facts and independently generating useful actions remain distinct claims.

## Round 195 trajectory audit

The [4,403-parameter reader](../notes/results/link-reader.md) learned local decisions. It followed longer chains with a supplied rule that copies the selected value back into the query. A [self-similarity reference](../notes/results/relative-reader.md) reduced unsupported answers across three fits from 405 to 20 on matched fresh worlds. The supervised controls still made fewer errors. A [5,427-parameter challenger](../notes/results/foreign-reply.md) learned to construct a usable latent query from an unaligned reply. It solved 1,018 to 1,019 of 1,024 complete four-link runs per fit. Resetting the query or training on shuffled targets left zero full successes. The adapter learned one fixed coordinate conversion from paired examples. Its training objective did not beat direct coordinate supervision by the required margin.

We retired two donor hypotheses. A [single addition](../notes/results/ordered-pulse.md) changed as many 8B choices as an ordered sequence. Neither teacher qualified for [two consecutive lookups](../notes/results/compose-screen.md) on the fixed prompt. No teacher computation has entered the reader. These results leave other interfaces and forms of transfer open.

**Next decision.** Give the same reader a choice to spend one memory access. Require it to preserve the pending query, resume work and handle absent or conflicting replies. A unique but false record may require independent evidence. Keep the public model unchanged until a challenger retains the original capabilities and passes the safety checks.
