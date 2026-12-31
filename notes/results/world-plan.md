# M4, plan v2: a world big enough for a 64M core

**Status: reworked after review M4R; waiting for its second review. No `eval_*` split of v2 has been embedded or
read. Do not embed one before that review passes. After that, a change is a new version and a new seed set.**

2026-12-31. Node G9 (serves G5, G6, G8 through its sentences). Version `m4-world-v2` (`meta.json`). Code:
`jepa_play/world.py` (generator, solver), `experiments/build_world.py`, `experiments/embed_world.py`,
`jepa_play/corpus.py` (loader, leakage checker), `jepa_play/controls.py` (lazy readers, text solver),
`tests/test_world.py` (129 tests). Format: `orch/tasks/SPEC-corpus.md`, v0, M4 owns it.

Code generates the world, so text, picture and answer cannot disagree. The teacher supplies vectors only.

## The world

- **Objects:** 30. Ids 0 to 19 are the ladder's twenty; 20 to 29 are new drawings that never appear in train.
- **Sides:** left, right, top, bottom. A fact is stored as (a, "left"|"top", b). **For every pair, both objects take
  both places**, so the names' alphabetical order says nothing.
- **Forms:** 48 wording templates, ids 0 to 23 for one-fact (level 2) scenes, 24 to 47 for chain forms. Six of each
  24 are held out per seed. Facts are said in random order and each is mirrored half the time.
- **Chains:** one direction per step. Straight chains answer a side; turning chains answer "cannot tell". Train has
  chains of one and two facts.
- **One-fact "where":** one fact said in a chain form, asked "where is a from b?", answers a side. So one fact in
  the text does not mean "cannot tell". Its 600 recipes are dealt 400 to train and 200 to dev.
- **Labels:** 0 answerable (turning chains included), 1 a fact is missing, 2 contradictory facts. No phrase marks
  a label; the solver run on the recipe decides it.
- **Pictures:** two objects placed with jitter, and the question in words: "what is on the left?", "what is left of
  the ball?" (answer an object) or "where is the star from the ball?" (answer a side, what G5 needs). The caption
  never holds the answer. The 2,400 object asks and 600 side asks of train pairs are dealt: 400 + 200 to
  `eval_pictures`, 200 + 100 to dev, the rest to train. No picture recipe is in two splits. Train repeats its
  recipes with new jitter, so the share holds at full size.
- **Vocabulary:** training words plus all 30 object names (120 tokens small, 122 full). A held-out object is never
  `<unk>`; words of held-out forms are.

## The split plan (drawn from `default_rng([seed, 1])` before any wording)

| Split | What it holds | Facts | Label | Small | Full |
|---|---|---|---|---|---|
| train | old objects, train forms, train pairs and triples; no pool recipe; about 15 % of answerable as pictures | 1, 2 | 0, 8 % label 1, 4 % label 2 (drawn shares) | 4,000 | 40,000 |
| dev | dev half of the pools and new recipes; half of the items in held-out forms, missing and contradictory too; pictures | 1, 2 | 0, 1, 2 | 600 | 2,000 |
| eval_known | answerable items of the eval half of the pools, train forms | 1, 2 | 0 | 600 | 900 |
| eval_new_wording | training recipes in the held-out forms | 1, 2 | 0 | 600 | 3,000 |
| eval_new_pair | 40 pairs train never puts together | 1 | 0 | 300 | 300 |
| eval_new_object | one new object with an old one. Two thirds ask an object, one third a side. **A new name never trained cannot be mapped to its answer vector: items whose answer is a new object are not scored** (`corpus.scored_rows`) | 1 | 0 | 400 | 1,500 |
| eval_new_triple | 56 triples train never puts together | 2 | 0 | 400 | 1,000 |
| eval_longer_chains | **3 and 4 facts; half in train forms, half in held-out forms** (the G6 sub-cell) | 3, 4 | 0 | 400 | 2,000 |
| eval_transfer | 4 transfer objects inside chains with old ones | 2 | 0 | 400 | 2,000 |
| eval_missing | 250 with a fact missing, 150 contradictions, exact at both sizes | 1, 2 | 1, 2 | 400 | 400 |
| eval_pictures | train pairs, picture input; two thirds object asks, one third side asks | 1 | 0 | 400 | 600 |

Totals: small 8,500 items, full 55,700.

**Pools.** 25 % of the level 2 object recipes and of the two-fact chain recipes over train triples are held out of
train, then split in half: `eval_known` draws from one half, dev from the other. Tuning on dev never sees an
`eval_known` recipe.

**Contradictions.** The 300 recipes (pair, axis) of train pairs are dealt: 150 reserved for `eval_missing`, 50 to
dev, 100 to train. So full dev holds 50 contradiction items at most.

**Full build, train and dev** (the only splits looked at):

| Seed | train labels 0 / 1 / 2 | train pictures | train one-fact "where" (answerable text) | dev labels 0 / 1 / 2 | dev pictures | dev one-fact "where" |
|---|---|---|---|---|---|---|
| 101 | 33,710 / 4,267 / 2,023 | 5,563 | 4,541 | 1,637 / 313 / 50 | 257 | 84 |
| 102 | 33,744 / 4,296 / 1,960 | 5,451 | 4,514 | 1,642 / 308 / 50 | 255 | 84 |
| 103 | 33,721 / 4,187 / 2,092 | 5,578 | 4,498 | 1,612 / 338 / 50 | 258 | 77 |

All eleven splits fill to the sizes above at seeds 101 to 103 (counted only).

## The bar

`by_ask`: the scored items are grouped by what a reader can see in the question (picture or text, the ask, the
number of facts); each group takes its strongest lazy reader; the bar is that combined reader's fraction right. It
is never below a single reader applied to the whole split. Never in it: the script solver; `end_facts` on two
facts, and `end_facts` and `one_fact` on one fact (there they are the task itself). On `eval_missing` the bar is
`always_abstain`. A model counts in a split only above the bar.

Readers: chance, commonest answer, commonest object (pictures), name order, word bag, other object ("of": the
other named object; "on": a coin between the two; about 75 % on level 2), known object (one new name: answer the
other), one fact, end facts, fact count, phrases, always abstain.

Controls, small build of seed 101, scored items. A single reader's number is over the items it can answer.

| Split | chance | commonest | picture_commonest | name_order | word_bag | other_object | one_fact | end_facts | fact_count | phrases | always_abstain | **bar** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 0.040 | 0.137 | 0.042 | 0.500 | 0.522 | 0.754 | 0.743 | 1.000 | 0.207 | 0.113 | 0.137 | **0.699** |
| dev | 0.040 | 0.217 | 0.023 | 0.521 | 0.403 | 0.726 | 0.604 | 1.000 | 0.294 | 0.095 | 0.217 | **0.593** |

The script solver scores 1.000 on train and dev. `end_facts` is 1.000 there because no chain is longer than two.
The eval rows are computed after the review. The tests assert, on retired seed 0, that every split's bar except
`eval_missing`'s is under 0.95.

## Cells reported apart (`controls.cell_scores`)

By ask ("on", "of", "where", picture and picture ask), number of facts, answer (side, object, "cannot tell"), and
training or held-out form, alone and per length. Bars on dev, seed 101 (n): on 0.518 (110), of 1.000 (91), where
0.502 (315), one fact 0.652 (282), two facts 0.521 (234), held-out form 0.656 (192), train form 0.633 (237),
two facts in a held-out form 0.642 (106), picture 0.598 (87), picture side ask 0.344 (32), side 0.778 (203),
"cannot tell" 1.000 (112).

## Cells that cannot be won alone (bar 1.0)

- "of" asks with two objects, in text and pictures: the other named object is always right. Read them beside "on".
- Cells chosen by their answer "cannot tell": always abstaining is right there. Read them beside the side cells.
- The object asks of `eval_new_object`: the one familiar name is the answer. **Only its side asks test transfer.**
- `eval_missing`: the bar is 1.0 by definition, so it never counts alone. It guards the answerable cells.
- Missing-fact items have a second shortcut: one asked object is absent from the facts. That is also the honest
  reason for "cannot tell", so the corpus cannot tell the two readers apart.

Open for the reviewer: whether `eval_missing` should be scored together with matched answerable chains (a paired
score), which would give it a bar a core can beat. Not done here, because it changes a criterion.

## Leakage checks

`corpus.check_leakage` reads every item's text back with its own reader and refuses: a held-out form, object, pair,
triple or pool recipe in train; an eval or dev recipe that train has; repeated recipes in an eval split; dev using
an `eval_known` recipe; chains over two facts in train; pictures outside their splits, repeated across splits or
with the answer in the caption; no side ask or no object ask in `eval_pictures`; missing words or object names in
the vocabulary; one orientation; a label phrase; a reserved contradiction told elsewhere; wrong label counts in
`eval_missing`; longer chains in only one kind of form. The tests plant leaks in copies of the corpus. The clean
small build (seeds 101 and, in tests, 0) and the full build of retired seed 0 pass.

## Seeds, protocol, cost

- **Frozen seeds of v2: 101, 102, 103.** Seeds 0, 1, 2 are retired (their eval items were seen); tests use them.
- Only dev is looked at while anything is tuned. `embed_world` refuses an `eval_*` name without `--allow-eval`,
  which only the lead's RO02 job gives, after the review.
- Teacher: EmbeddingGemma 2 at `f9972ac2`. Local check build fingerprint before embedding:
  `1a9baa59cf1374186774a8cde5f8a77171cc73774909246dd0dd5ec3832edd27` (seed 101, small).
- **Measured on the local 3090** (machine load about 85): 320 to 370 texts/s at batch 8; 8.7 pictures/s at batch 4
  (768 px, warm compile cache). Full build per seed: about 53,700 texts (3 min) and 6,400 pictures (12 min), so
  **about 16 minutes on one 3090** plus load and compile. Set `XLA_FLAGS=--xla_gpu_enable_triton_gemm=false`
  alone: without it the picture model took minutes to compile.

## RO02 command (after the review, from a checkout that holds these files; not yet run)

Read `nvidia-smi -L` on RO02 and set `G` to an index it lists. The corpora stay in the project directory on RO02;
only meta, answers and the check reports come back with the wrapper.

```bash
G=0
W=/media/docker/work/jepa-play/world-v2
stage=$(mktemp -d); cp -r jepa_play experiments "$stage/"
orch-ro02 jepa-play "$stage" -o out/ro02/world-v2 -- ". /media/docker/work/jepa-play/env/env.sh &&
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES='"$G"' XLA_FLAGS=--xla_gpu_enable_triton_gemm=false &&
mkdir -p '"$W"' &&
S=train,dev,eval_known,eval_new_wording,eval_new_pair,eval_new_object,eval_new_triple,eval_longer_chains,eval_transfer,eval_missing,eval_pictures &&
for seed in 101 102 103; do d='"$W"'/full-$seed &&
  JAX_PLATFORMS=cpu "$JEPA_MAIN" -m experiments.build_world --size full --seed $seed --out $d &&
  JAX_PLATFORMS=cpu "$JEPA_MAIN" -c "from jepa_play import corpus as C; C.check_leakage(C.load(\"$d\", with_vectors=False))" &&
  "$JEPA_TEACHER" -m experiments.embed_world --corpus $d --splits $S --allow-eval --chunk 2048 &&
  rm -f $d/_work/*.text.*.npz $d/_work/*.image.*.npz || exit 1
done"
```

## Review

**M4R (Claude, reviewer only, 31 December 2026): REJECT** of the plan of 19:09
(`orch/handbacks/M4R-world-plan-review.md`). A reader of names' order got 100 % on level 2 held-out sets, label
phrases gave `eval_missing` away, train had no pictures, and the bar held readers at 100 %. The split design was
judged sound.

Rework (M4C), change by change:

1. Both orientations for every pair, in recipe ids and checker; name-order control, near 0.5.
2. All object names in the vocabulary; `eval_new_object` scores only answers that were trained, and asks sides too.
3. Pictures in train and dev, jittered, apart from `eval_pictures`; side asks from pictures.
4. Label phrases removed; answerable one-fact "where" items, in train and in both kinds of dev forms.
5. Bar replaced by `by_ask`; script never; other object and known object added; always-abstain printed.
6. 150 contradiction recipes reserved; `eval_missing` holds exactly 250 + 150, checked.
7. Pools split between dev and `eval_known`.
8. `eval_longer_chains` half in held-out forms.
9. Cells by ask, length, answer and form.
10. Counts from the code and measured rates, above.

**Second review** (the lead, on a GLM model, 31 December 2026, 21:50; the rework was built by Claude, so this is the
one cross-family review available tonight; GPT and Gemini return on 4 and 5 January): **APPROVE WITH CHANGES**.
Provisional. Every blocking item of M4R was checked on the built small corpus of seed 101, on train and dev only,
with the corpus's own reader: the eval files carry no vectors; `check_leakage` reports nothing; the name-order
reader is 0.500 on train and 0.521 on dev (it was 1.000); no label phrase in 4,600 texts; train holds 553 picture
items and 1,557 "where is" asks; 279 of the 400 `eval_new_object` rows are scored; the bar is 0.699 and 0.593 with
the script solver and the two-fact end-facts reader outside it. `tests/test_world.py`: 129 passed under the lead.

- **Embedding of all splits may start** under this plan, seeds 101 to 103, after the command changes below.
- **Before any score is read on `eval_missing`: a paired rule, written in the battery plan.** The bar there is 1.0
  because abstaining is always right, so no core can count in that split alone, and missing information is part of
  the project goal. Score it with matched answerable chains, where always abstaining costs half. Until that rule is
  written, a number on `eval_missing` is reported and counts in no verdict.
- **Limit, recorded:** in a missing-fact item the asked object is absent from the facts, so "cannot tell" can be
  reached without reading the chain. The corpus cannot tell the two readers apart.
- **Command:** `CUDA_DEVICE_ORDER=PCI_BUS_ID` with an explicit `CUDA_VISIBLE_DEVICES` chosen from `nvidia-smi -L`;
  the corpora go under `/media/docker/work/jepa-play/world-v2/`, not under `out/` (about 1 GB per seed over a slow
  link, and the wrapper removes its scratch); only meta, answers and the check reports come back.
- **First corpus fit:** confirm that M1's trainer takes a vocabulary of 120 to 122 with the special tokens, with a
  few-step smoke, before any long fit.

## The paired rule for missing information

2026-12-31, M5BW (builder: Claude). Written before any score. Code: `experiments/world_battery.py`, `sibling`.

`eval_missing` alone has the bar 1.0: always abstaining is right. Each of its items gets one **answerable sibling** with
the same number of facts, the same `form_id` (all of `eval_missing` is in training forms) and one fact changed. The
sibling is made from the item's own fields by rule, not searched for in another split: the corpus's splits hold almost
no answerable item that differs from a given missing item by one fact in the same form. Its text is worded by
`world.question` in the item's form and read back with the corpus's reader and solver.

- **One fact told (one is missing):** the told fact is replaced by a fact about the two asked objects, on the same axis
  if possible, else the other; the question stays. Answer: a side.
- **Two facts that contradict:** one of them is kept, chosen by the item's seed; the other is replaced by a fact that
  continues the line to a third train object (no held-out pair or triple); the question asks the two ends of this
  chain. Answer: a side.
- **Never a train recipe** (facts and ask, in any wording). The choice is fixed by corpus seed, split and row.
- **When none exists** (every candidate is a train recipe), the item leaves both halves and is counted. On retired
  seed 0 this is 13 of 400 (small) and 60 of 400 (full), all one-fact items. Above 25 % the pair gives no verdict.

Two numbers per core, on the same items: **right on the siblings**, and **"cannot tell" on the missing and
contradictory items**. Always abstaining scores 0 and 1; their mean, `pair`, has the bar 0.5. The same is shown for
dev's missing and contradictory items, which may be watched while tuning; dev decides nothing.

**Limits.** In a missing-fact item one asked object is absent from the facts, and in its sibling both are present, so
"cannot tell unless both asked objects are named" separates that half without reading the relation. The sibling
of a contradiction is a straight chain, where the fact about x alone gives the side. The pair shows that abstention is
selective; it does not show reasoning. On the full build of seed 0 the lazy `one_fact` reader gets 1.00 on the
siblings and 0.70 on the missing items (`end_facts` 1.00 and 0.44): these are printed beside the core.

## Gate

**Proposed by the builder (M5BW, Claude Sonnet, 31 December 2026); fixed by the lead on 1 January 2027, before any
score.** Code: `world_gate()` in `experiments/world_battery.py`; the paragraph and the code say the same. No `eval_*`
score of v2 existed when this was written or fixed.

**The world gate is one rule.** Four batteries over seeds 101 to 103, all read at K = 4, all from the last step of
40,000 at batch 128 and trained and scored on the same three corpora: the 64M core (`s64m`, InfoNCE), the 16M core
(`s16m`, InfoNCE), and the same two sizes without a teacher (`classes`). A difference is 64M minus 16M on a cell,
paired by seed, with its 95 % t interval over two degrees of freedom (t = 4.303); it is "above zero" or "below zero"
only if the whole interval is. The **deciding cell** is `eval_longer_chains | form_held_out` (three and four facts in
held-out forms). The **floor cells** are `eval_known` and `eval_longer_chains | form_train`; the **transfer cells** are
`eval_new_object | answer_side`, `eval_transfer` and `eval_pictures`; the **missing pair** is
`eval_missing | answerable sibling` and `eval_missing | cannot tell on missing`. The first outcome that applies is the
result:
(1) **no world verdict**, if a battery, a seed, a split or a checkpoint is missing, an arm, a size, K, the budget, the
batch, the last-step rule or the corpora are not as stated, the leakage check did not run clean, the four
configurations differ in more than size and arm, or more than 25 % of `eval_missing` has no sibling;
(2) **fail: cells lost**, if the difference is below zero on any floor cell, transfer cell or either half of the pair;
(3) **pass**, if on the deciding cell the difference is above zero, the 64M core minus the bar (the strongest lazy
reader by ask, per seed) is above zero, and the difference of the two cores without a teacher is above zero as well;
(4) **teacher's gain, not size**, if the first two of (3) hold and the cores without a teacher do not show the gain;
(5) **gain on transfer or new wording, not on longer chains**, if the difference is above zero on a transfer cell or
on `eval_new_wording` without what (3) needs;
(6) **inconclusive**, if neither of the two intervals of the 64M core on the deciding cell (against the 16M core,
against the bar) is at or below zero as a whole and at least one includes zero;
(7) **fail: no gain on longer chains**, otherwise.
Only (3) passes.

**What three seeds can show.** The half width of an interval is 4.303 / √3 = 2.48 times the standard deviation of the
three per-seed differences (with five seeds it was 1.24 times). A cell can be won: gains of 5, 6 and 7 points give 3.5
to 8.5. But the mean gain must exceed 2.48 standard deviations, so gains of 2, 6 and 10 points, all positive, stay
inconclusive (-3.9 to 15.9). The power is low: a real gain of a few points will most likely read "inconclusive", and a
loss of a few points will most likely not trip (2). Neither is evidence of equality. Adding seeds would be a new
version of this gate, fixed before any score of the new seeds.

**What the lead fixed (1 January 2027, 00:07, before any score; reviewer of the builder's proposal).** The rule
stands as proposed: one rule, seven ordered outcomes, only (3) passes; the deciding cell, the floor cells, the transfer
cells and the two halves of the missing pair as written; no verdict without a clean leakage check, the same budget,
batch, corpora and last step for all four, or with more than 25 % of `eval_missing` without a sibling. Three things
are said here so that they are not read otherwise afterwards:
- The transfer cells are loss cells, not a way to pass: a core that loses on `eval_new_object | answer_side`,
  `eval_transfer` or `eval_pictures` fails (2), and the lost cells are named with the outcome. A gain there alone is
  (5). Transfer is reported apart in the battery and has its own gate when a second task exists.
- With three seeds every verdict is **provisional**, a pass included: the half width of an interval is 2.48 standard
  deviations of the per-seed differences. "Inconclusive" is the expected reading of a gain of a few points, and it is
  not evidence of equality. A version with five seeds is a new version of this gate, written before any score of the
  new seeds.
- The missing pair shows that abstention is selective (right on the siblings, "cannot tell" on the missing items); by
  the limits above it does not show reasoning, and it is reported as such beside any verdict.

**Reported, not decided:** every other cell and split with its bar and every lazy reader, K = 1, 2 and 8, the script
solver, and `pair`. A cell whose bar is 1.0 ("of" asks, "cannot tell" cells, `eval_missing` whole) is marked
`floor only`.
