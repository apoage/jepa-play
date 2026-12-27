# JEPA-play

A holiday side project, purely experimental. Build the smallest thing that answers one question, on the hardware that is here.

## Goal

**The model owns the computational trajectory.** This is the objective. The core
must decide what to predict, inspect or retrieve, when to reconsider, and when
to stop. Knowledge can grow outside the model. Reasoning stays inside it.
Compare improvements at fixed size before scaling.

Build a small JEPA-style world model that can reason and plan on its own. It should work with the large teacher offline and the external knowledge store disconnected. When it lacks a fact, it should recognize the gap.

A large local LLM can teach the core during training. We also want to extract knowledge from it offline into a searchable store of facts and relationships. With that store connected, the core decides what to retrieve and how to use it. Neither mode runs the large LLM at query time.

**Every response has a visual stream.** Associate each text segment (one token or a block of tokens) with a visual expression of its latent state. A colorful smudge is a valid result. A lightweight renderer can display it while the model speaks. Reasoning and text generation must never wait for rendering. More elaborate rendering, including diffusion, is optional.

Later, use the same segment boundaries to synchronize text-to-speech playback with the visuals. Show each segment's visual while its words are being read aloud.

**How we'll tell.** Test the same core with retrieval off and on. Measure what it can solve independently, what retrieval adds, and whether it recognizes missing information. Check that every segment has a corresponding visual and measure the impact on text latency and throughput. Recognizable images are optional.

**The question.** Can it climb from associations to relations to deduction, and does thinking longer ever beat answering straight away?

## Research roadmap

Start with [the research audit and next experiments](ideas/10-research-path.md).
The immediate question is whether one core can choose, revise and stop its own
actions. The [architecture](ideas/09-the-knot.md) and [direct weight construction
proposal](ideas/11-weight-space-programming.md) describe the longer-term hypothesis.

The [research roadmap](roadmap.html) is a local HTML page. Open it in a browser
from your checkout (GitHub shows only its source). On Linux, run this from the
repository root.

```bash
xdg-open roadmap.html
```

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

## Try the offline navigator

The [guarded terminal demo](notes/results/guarded-demo.md) uses the frozen
local bundle by default. The second name shows the kind of answer you want.
With the required local files in place, try the same question twice.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.guarded_demo Kabul Albanian
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.guarded_demo Kabul Albanian --connected
```

The offline navigator reports a gap. With the local evidence store connected,
it follows Kabul → Afghanistan → Afghan. Both modes show a tile for each
response segment. Add `--plain` for ASCII output.

### Fit and visualize a navigator

Give it a name and a second name that exemplifies the kind of answer you want.
The first command fits the small model on 40 familiar triples, then answers
without the teacher or external store. Paris leads to France and then French.
The second command uses the local atlas and previously exported Glimmer vectors
on Terminus. Both commands print each step and write a PPM color tile per segment.

```bash
OPENBLAS_NUM_THREADS=1 orch-res run gpu -- .venv/bin/python -m experiments.live_expression --demo Paris German --output-dir /tmp/jepa-paris
OPENBLAS_NUM_THREADS=1 orch-res run gpu -- .venv/bin/python -m experiments.live_expression --demo Reykjavik German --connected --output-dir /tmp/jepa-iceland
```

The [offline comparison](notes/results/offline-core.md) tests recall, two-step
plans, unknown names and corrupted adjective links. The [live benchmark](notes/results/live-expression.md)
checks text and tile coverage and measures producer latency. Colors express
the predicted state, so two names that play the same role can look alike.

### Try a clarification in the terminal

The [interactive demo](notes/results/ask-example.md) shows a small color tile
for each step. It loads the [saved navigator](notes/results/offline-bundle.md)
from `.data/j91/navigator.npz`. Connected mode also needs
`.data/checked-evidence.json` and the local Glimmer token exports under
`.data/glimmer-tokens/`. These files stay outside Git.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.ask_example France Berlin
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.ask_example Albanian Algiers --connected
```

The first command returns Paris. In the second, the navigator recognizes
Albanian but lacks evidence for Algiers. Enter `Luanda` as another example
of a capital to see the two steps through Albania to Tirana. Press Enter
without typing to decline. Add `--plain` for text-only terminals.

### Live two-option menu demo (J134)

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.menu_demo --plain France Berlin
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.menu_demo --plain Albania Algerian --connected
```

The first command loads only `.data/j91/navigator.npz` and answers Paris.
Offline mode declines requests about unfamiliar entities.

The second command uses the local evidence store and asks you to choose
between Amsterdam and Australian. Enter `1` for the nationality example to
get Albanian. Enter `0` for the capital example and the demo withholds the
answer because it cannot verify the evidence. Any other input ends the
exchange. Remove `--plain` for color tiles.

The menu appears when the navigator can verify the source and offer two
familiar examples for an unknown goal. Your choice supplies the goal.
This demo uses a fixed set of relationships and prefiltered evidence.

### Run with compact evidence

Build the evidence file once on Terminus. The demo then needs the file and
the presented atlas facts. It fits the local core at startup and can run
without the large Glimmer exports. Both lookup directions must agree before
the evidence check can allow a capital or adjective link.

```bash
OPENBLAS_NUM_THREADS=1 orch-res run gpu -- .venv/bin/python -m experiments.compact_evidence --build .data/checked-evidence.json
OPENBLAS_NUM_THREADS=1 orch-res run gpu -- .venv/bin/python -m experiments.compact_evidence --demo Reykjavik German --evidence .data/checked-evidence.json --output-dir /tmp/jepa-checked
```

The [compact evidence benchmark](notes/results/compact-evidence.md) covers
55 countries. The file records predicted name states and approved pairs for
that vocabulary. It carries relation information and can veto a lookup.
Deleting a fact still leaves the navigator unable to retrieve it.

## Compare offline and connected plans

The [plan stream demo](notes/results/plan-stream.md) fits two local actions from
unlabelled examples. It runs the same 12 synthetic goals with and without
retrieval. Each text step gets a color tile from the predicted state. A refusal
shows the starting state. The planner searches a fixed three-step grammar.

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.plan_stream --demo-dir .data/plan-stream --show-text
```

Open `.data/plan-stream/index.html` to compare each pair. The benchmark rewrites
its local result files, including timings. Leave off `--show-text` to exclude
terminal output from the measurement.

## Browser demos

Open the [learned controller](demos/learned-operations.html) or the
[directly authored controller](demos/operation-viewer.html) in a browser.
Both replays use the same two development worlds. The final link is missing
in the second world. Each operation has a color tile from the controller’s
32-dimensional state. The labels are templates and playback speed is
illustrative. Both viewers work offline as shipped.

Regenerate the authored replay with
`JAX_PLATFORMS=cpu .venv/bin/python -m demos.build_operation_viewer`.
For the learned replay, append
`--aligned .data/j273/first/checkpoints/aligned_s1801.npz` after reproducing
[J273](experiments/comparison_features.py). The generator verifies the
checkpoint fingerprint before labeling the replay.

After a fresh checkout, build the local demo files on Terminus. Fitted parameters stay out of Git.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.harvest --saved
XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.dials
```

Open the [offline atlas](demos/atlas.html) locally to follow a two-step lookup through saved Glimmer facts. The [results](notes/results/harvest.md) cover familiar facts, disconnected memory and deliberately incorrect evidence.

For direct access to frozen weights, see the [Glimmer benchmark](notes/results/glimmer.md), [relation tests](notes/results/relations.md) and [multi-token follow-up](notes/results/multitoken.md).

Try [Two dials](demos/dials.html) locally to see the text and visual stream together. The [experiment report](notes/results/dials.md) compares a supplied state representation with a learned encoder.

1. [`ideas/07-left-or-right.md`](ideas/07-left-or-right.md): the first experiment. No training. Does the teacher know left from right?
2. [`ideas/06-ladder.md`](ideas/06-ladder.md): the plan. Generated cards, four levels, tests.
3. [`notes/scout/things-that-fooled-us.md`](notes/scout/things-that-fooled-us.md): 15 questions to ask before believing a good result.

## Ideas

| File | What | Role now |
|---|---|---|
| `07-left-or-right` | test the teacher's embeddings | **first experiment** |
| [10 · Research path](ideas/10-research-path.md) | action selection, control of the loop, memory and expression | **current plan** |
| [09 · The knot](ideas/09-the-knot.md) | recurrent reasoning and trainable specialist interfaces | architecture hypothesis |
| [11 · Weight-space programming](ideas/11-weight-space-programming.md) | write circuits directly and compare with learning | tested in branch worlds |
| `06-ladder` | association, relation, deduction, transfer on generated cards | original evaluation ladder |
| `08-map-and-giant` | Pirate JEPA: tiny navigator, ignorance map, hallucination fee, knowledge on disk | early retrieval experiments and the offline atlas |
| `05-toddler-school` | Python as physics, LLM as playmate, reward for the mouth only | later |
| `04-inner-world` | the full system: ears, eyes, thinking core, mouth | the big picture |
| `01`, `02`, `03` | distil, speak, imagine | the original three-part plan, folded into 04 and 06 |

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

## Rules

- **JAX, no PyTorch** (owner, 2026-12-21).
- **Do not trust something because it is new.** New parts get used once they pass a small test. "Flex drafted" = new, unproven, good vibe.
- No result without the config and the seed, and for planning tasks the goal rule that produced it.
- Reward trains the mouth, never the core.
- Paper metadata comes from the arXiv API, never from memory: `research/search/parse_arxiv.py ids <ids>`, then `build_index.py`.
- A paper is `metadata only - not read` until someone writes a note for it under `notes/`.
- Local open models only for now.
- The GPU is shared with other projects: take the lease (`orch-res run gpu`) for anything that trains.
- Other people's papers, weights, datasets, transcripts and source code stay out of git unless their licence clearly allows it.

## Hardware and environment

- 1x RTX 3090, 24 GB, driver 580.196.07.
- `.venv` (Python 3.12): jax 0.12.2 with the CUDA 12 plugin, equinox 0.13.8, optax 0.2.9, grain 0.2.19. `pyproject.toml` and `uv.lock` pin the core packages.
- **Do not upgrade JAX casually.** The release after 0.12.2 is set to refuse CUDA 12 on this card. Move to `jax[cuda13]` first, as its own job,
  and rerun the smoke test.
- Set `XLA_PYTHON_CLIENT_PREALLOCATE=false`, or JAX takes about 75 % of the VRAM up front.
- `third_party/jepax` is a source of parts, not the base. Known problems: the EB-JEPA ViT path crashes, `--bfloat16` is float32 again after
  one step, and I-JEPA training does not shuffle.

## Run the tests

```
UV_PROJECT_ENVIRONMENT=.venv-dev uv sync --locked      # add --extra cuda13 for a recent NVIDIA card
JAX_PLATFORMS=cpu .venv-dev/bin/python -m pytest -q
```

The code is not installed as a package on purpose, so every git worktree tests its own copy. Do not run a plain `uv sync` next to an
older `.venv` that holds extra packages: it removes whatever is not in the lock file.

## Layout

```
jepa_play/     model, data generation and evaluation code
tests/         pytest, runs on CPU
ideas/         one file per idea: question, smallest test, metric, what would falsify it
notes/         dated notes on things read and run
notes/scout/   scout reports: tricks from Trader, recent JAX tools, things that fooled us (`-2` = second, less checked run)
research/      papers.json (62 curated papers), README.md (reading list), search/ (queries and raw hits)
smoke/         config and logs of the jepax smoke test
tools/         torchvision shim, so jepax runs without PyTorch
prompt search.md   the prompts behind two of the scout reports
```

Not in git: `.venv`, `.data`, `.checkpoints`, `third_party` (jepax, Apache-2.0: clone it from `sugolov/jepax` at 97964a9).

Trader is the older project, published as [Poppy](https://github.com/apoage/Poppy).

## Licence

MIT, for what was written here. `research/` holds arXiv metadata and abstracts, which belong to their authors and arXiv.

## Where it came from

The video [JEPA Is this the End of LLMs?](https://www.youtube.com/watch?v=Kk25mhGvTsU) (Kai, 21 Dec 2026). What is still useful from it:

- The models are small enough for a 3090: ViT-Tiny and ViT-Small in SADL, 15M parameters in LeWorldModel.
- Collapse was hiding under a BatchNorm layer in the projector. Watch the encoder, not the projector.
- Changing only the goal rule moved LeWorldModel from 84 % to 8 %. Hidden settings can matter more than the method.

These are the video's claims. `research/video-claims-check.md` says which ones the abstracts support.
