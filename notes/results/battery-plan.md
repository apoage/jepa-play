# Battery plan: cells, controls, seeds and the gate for G9

Written 2026-12-31, before any core above 1.3M parameters was scored on any cell. The battery is `experiments/battery.py`;
its tests are `tests/test_battery.py`. The first run, on the J08 checkpoints, is in [battery-j08.md](battery-j08.md).

**Why this note exists.** Tree node G9 asks whether a 64M core recombines better than the 1.3M core on new forms, longer
chains and transfer. A yardstick written after the 64M fit would bend to it. So the cells, the controls, the seeds, the
decision rule and the gate are fixed here. What review changed is recorded below the plan, under its own heading.

## What the battery measures

One run, one core, one `battery.json`:

    JAX_PLATFORMS=cpu .venv/bin/python -m experiments.battery --core tiny --arm infonce \
        --ckpt .checkpoints/tiny_core/infonce_seed{s}.eqx --solved .data/solved --seeds 0 1 2 3 4 --out battery.json

Every control is computed again on the cards of the same seed and goes through the same scoring as the core. Nothing
is copied from an earlier table. The cells keep the J08 names so a battery row can be laid beside the J08 row.

### Cells

The J08 ladder (`make_ladder(seed)`, `jepa_play/cards/ladder.py`), all of it, named as in `experiments/tiny_core.py`:

| Group | Cells | What is new to the core |
|---|---|---|
| Association | `1 \| test_wording` | the sentence form |
| Relation, known forms | `2 \| test_combination, new pair \| on`, `2 \| test_combination, new object_side \| on`, and the "of" twins | the pair, the object-side combination |
| Relation, sub-cells | `... \| no leaning object`, `... \| with a leaning object`, `... \| answer never seen on that side`, `... \| answer is the other object` | whether a side was seen for that object |
| Relation, new forms | `2 \| test_wording \| on`, `2 \| test_wording \| of` | the sentence form |
| Deduction, known forms | `3 \| test_combination, new triple` and its "left or right" / "cannot tell" halves | the triple |
| Chains | `3 \| test_longer`, by `length 4` / `length 5`, by answer, and `answer cannot tell, end facts agree` | three and four facts |
| Deduction, new forms | `3 \| test_wording` and its halves | the sentence form |

"Transfer" in G9 is the move from known to new sentence forms on the same facts, and from trained triples to new
triples in known forms. A transfer to another task is a separate gate (AGENTS.md) and not in this battery.

### Controls and the bar

Lazy readers, each fitted on the train cards of the level, as J07's `lazy_scores` fits them, scored per text:

- `word_bag`: ridge from the question's words, order lost.
- `word_bag_kind`: the same, fitted on the train cards that ask the same kind of question (level 2).
- `commonest`: always the commonest train answer of the level.
- `coin`: a fair flip between the two objects of the scene, in expectation; "of" questions give the other object.
- `one_fact`: level 3, the side of the fact about x. Two thirds of the cards.
- `end_facts`: level 3, the facts about x and about y, those between ignored. The whole task on a triple, about 88 % of the chains.

J07's `average vector` (the mean train answer of the level, by cosine) is reported but is **not** in the bar: it is a
control for "did anything move", not a reader of the question.

**The bar of a cell is the strongest lazy reader in each seed.** As in J07's `BARS`, `end_facts` makes the bar only on
the longer chains: on a triple (any split) the two end facts *are* the whole task, so there it is reported as a control
and is not a shortcut; the bar on the triple cells is `one_fact`. A cell is won when the 95 % t interval of
(core - bar), paired by seed, lies above zero. It is lost when the interval lies below zero. When there is no difference
on any seed the cell is tied. Otherwise it is inconclusive. Inconclusive is reported apart from equal: "equal" would
need an equivalence test, which this battery does not run.

**The "of" cells are a floor.** The coin is 100 % on every "of" cell, so no core can be above the bar there. They are
marked `floor only` in the JSON and are only ever used to see that the 64M core did not lose against the small reference.

`end_facts` is left out of the bar on the triple cells (`test_combination, new triple` and its halves, `test_wording`
and its halves) and stays on every `test_longer` cell.

Also reported, not in the bar: the core at K = 1, 2 and 8 beside the K that decides (4 for the J08 settings), so a
bigger core cannot win by a different K being quietly chosen.

### Seeds and intervals

Five seeds, 0 to 4, the J08 seeds and cards. Paired comparisons over seeds: every core sees the same cards of the same
seed, and the difference is taken seed by seed. The interval is Student's t with 4 degrees of freedom (2.776), as in J08.
With fewer than five seeds the interval is still computed but marked in the JSON by the `seeds` list; the gate needs five.

### What every table states

Teacher (name and revision, from J07's record), data (`make_ladder`, seeds), what the host supplied (the teacher's
answer vectors, the card code, the vocabulary of the training texts, the lazy readers' recipe), the core (arm,
parameters, training configuration, checkpoint path), and every control's score beside the core's.

## Attribution: "training helps" apart from "the teacher or the JEPA helps"

The J08 control (`classes`, no teacher) is scored as a core of its own on the same cells. The difference
(teacher arm - `classes`) over seeds is the teacher's contribution, with its interval; the difference
(`classes` - bar) is what training alone buys. Both are in the tables. A gain that the `classes` arm also shows is
a gain of training, not of the teacher's space. For the 64M core the same-size arm without a teacher is required
(tree: "a same-size core trained without any teacher on the same cells").

## The gate for G9

Fixed on 31 December 2026, before any core above 1.3M parameters was scored; changed by the lead's review (C1, C2,
see "Review") before any 64M score. The code is `gate()` in `battery.py`; the paragraph and the code say the same.

**G9 is decided by one rule.** Four batteries over seeds 0 to 4, all read at K = 4: the 64M core (preset `s64m`,
InfoNCE, 63,936,384 parameters), the small reference (InfoNCE, 3,371,776 parameters: J08's width 128, depth 4 and 4
heads with the scaled core's state of 640, `--preset none --width 128 --depth 4 --heads 4`), and the same two sizes
trained without any teacher (`classes`; 63,459,480 and 2,894,872 parameters). All four are scale cores, trained by
the scaled trainer with K = 4 on the same corpus rows per seed, with the same sampler, steps and batch; the loss is
the same within a teacher pair. Only width and depth differ between the two sizes.
A difference is 64M minus small on a cell, paired by seed, with its 95 % t interval; it is "above zero" or "below zero"
only if the whole interval is. The first outcome that applies is the result:
(1) **no G9 verdict**, if a battery, a seed or a checkpoint is missing, or an arm, a size, K, the budget (steps and
batch), the corpus, the cards or the last-step rule is not as stated here;
(2) **fail: cells lost**, if the difference is below zero on any floor cell: `2 | test_combination, new pair | on`,
`2 | test_combination, new object_side | on`, `2 | test_combination, new pair | of`,
`2 | test_combination, new object_side | of`, `3 | test_combination, new triple`, `3 | test_longer`,
`2 | test_wording | of`, `2 | test_wording | on`, `3 | test_wording`;
(3) **pass**, if on `3 | test_longer` the difference is above zero, the 64M core minus the bar (the strongest lazy
reader per seed, the end-facts reader among them) is above zero, and the difference of the two cores without a teacher
is above zero as well;
(4) **teacher's gain, not size**, if the first two of (3) hold and the cores without a teacher do not show the gain;
(5) **paraphrase, not recombination**, if the difference is above zero on a new-wording cell (`1 | test_wording`,
`2 | test_wording | on`, `3 | test_wording`) without what (3) needs;
(6) **inconclusive**, if neither of the two intervals of the 64M core on `3 | test_longer` (against the small core,
against the bar) is at or below zero as a whole and at least one includes zero; the table names which;
(7) **fail: no recombination gain**, otherwise.
Only (3) passes G9. `2 | test_wording | on` and `3 | test_wording` are floor cells and new-form cells at once: a
loss there is a lost cell, a gain there alone is outcome (5).

**J08's cores are information.** J08's InfoNCE and `classes` cores (1.3M, trained as J08 trained them) are printed
beside the gate with `--j08`, as paired differences of the 64M core against each. They decide nothing and their
absence blocks nothing: J08 drew other batches, so that comparison mixes size with recipe.

A second way to a recombination gain, a cell of held-out recipes asked in held-out wordings, does not exist in the
ladder (M4's world corpus, added by M5B, is to have it). It counts only if its name and bar are written into this
paragraph and into `gate()` before any 64M score. Until then only `3 | test_longer` can pass the gate.

**The checkpoint rule.** The one checkpoint scored per seed is the last step of the fixed training budget, and no
`tune`, `dev`, `test_*` or `eval_*` score chooses it. A scale checkpoint whose step is not its config's `steps` gives
no verdict.

**Same data per seed.** All four cores of a seed train on the same data, J08's training rows of `make_ladder(seed)`,
written as a corpus by `experiments/ladder_corpus.py`, whose `check_leakage` compares those rows with the seed's
held-out wordings, pairs, object sides, triples and chains. The scale battery refuses a corpus whose rows are not
exactly these, and a checkpoint whose sidecar records another corpus; the gate refuses batteries whose corpus
fingerprints differ. The sampler is the trainer's for all four: rows drawn uniformly (level 1: 0.7 %, level 2: 68 %,
level 3: 31 % for seed 0).

One arm and one K decide. MSE, SIGReg and K = 1, 2, 8 are reported and decide nothing. The paired differences:

    python -m experiments.battery --battery battery-l64m-infonce.json --against battery-lsmall-infonce.json \
        --twin battery-l64m-classes.json battery-lsmall-classes.json \
        --j08 battery-j08-infonce.json battery-j08-classes.json --out gate-g9.json

If the outcome is not a pass, the next decision is the ledger's (ideas/10).

## What is not in the battery, and why

- **Picture inputs.** No core has been trained from pictures yet (G5). The corpus format has `input_kind` 1 and
  `input_vec` for it (SPEC-corpus); the battery takes a core that reads pictures when such a core exists. Until then a
  picture cell would score every core at the untrained level and say nothing.
- **Missing facts and contradictions** (`label_kind` 1 and 2 in the corpus). The J08 ladder has no such cards. M4's
  corpus is to add `eval_missing`; the battery reads a corpus directory when M4's loader lands, until then the cards.
- **Real corpora from M4.** `jepa_play/corpus.py` has not landed. The battery reads the J08 cells; a scale core is fed
  through the ladder written as a corpus. M4's cells are the first extension (M5B).
- **Transfer to another task.** A separate gate.
- **J07's "nearest training question" control.** It needs the teacher's vector of every test question, which J07 saved
  for the test split only; it is left out and named here.

## A scale core

    for s in 0 1 2 3 4; do
      JAX_PLATFORMS=cpu .venv/bin/python -m experiments.ladder_corpus --seed $s --out .data/ladder-corpus/seed$s --solved .data/solved
    done

    python -m experiments.battery --core scale --ckpt 'ckpts/64m_infonce_seed{s}/ckpt_00040000.npz' \
        --corpus '.data/ladder-corpus/seed{s}' --solved .data/solved --seeds 0 1 2 3 4 --out battery-64m-infonce.json

The corpus numbers J08's word i + 2 as id i + 4 and unknown words 3. An unknown word must be an empty place, as in
J08: the battery refuses a `core_scale` whose `UNK` is not 3 (the first M1 commits blanked only ids up to 1; M1's
rework blanks 3). Answers are picked against `train_core_scale.answer_targets`, the targets the core was trained on.
These centre on the mean over the 24 answers, J07's on the mean over training rows: the scales are 72.45 and 71.43.

## Run it on RO02

Inside the house-rule window. RO02's environment is `/media/docker/work/jepa-play/env/main/bin/python` (`env.sh` there
sets `JAX_PLATFORMS=cuda`). Checkpoints are kept in the project directory, `/media/docker/work/jepa-play/g9/`, because
the wrapper removes its scratch. Stage (M1's `core_scale.py` and `train_core_scale.py` must be in the checkout):

    JAX_PLATFORMS=cpu .venv/bin/python -m experiments.battery --core slim --solved .data/solved --out /tmp/g9-stage/solved
    cp -r experiments jepa_play pyproject.toml /tmp/g9-stage/
    cp -r .data/ladder-corpus /tmp/g9-stage/corpus
    cp notes/results/battery-j08-{infonce,classes}.json /tmp/g9-stage/

The fits: twenty, five seeds of each of `l64m-infonce`, `l64m-classes`, `lsmall-infonce`, `lsmall-classes`, 40,000
steps at batch 128 for every one, the trainer's defaults otherwise, the last checkpoint kept. The small ones take
`--preset none --width 128 --depth 4 --heads 4`. For one of them:

    XLA_PYTHON_CLIENT_PREALLOCATE=false $JEPA_MAIN -m experiments.train_core_scale --corpus corpus/seed$s \
      --preset none --width 128 --depth 4 --heads 4 --loss $loss --seed $s --steps 40000 --batch 128 --keep-ckpts 1 \
      --ckpt-dir /media/docker/work/jepa-play/$RUN/ckpt/ladder/lsmall-$loss-$s --goal-rule "G9, notes/results/battery-plan.md"

The battery and the gate (a GPU under a lease; on CPU the 64M forward passes take hours). `CK` is the directory of the
fits, `<name>-<seed>` below it; `{s}` stands for the seed:

    CK=/media/docker/work/jepa-play/$RUN/ckpt/ladder
    for name in l64m-infonce l64m-classes lsmall-infonce lsmall-classes; do
      XLA_PYTHON_CLIENT_PREALLOCATE=false $JEPA_MAIN -m experiments.battery --core scale \
        --ckpt "$CK/$name-{s}/ckpt_00040000.npz" --corpus 'corpus/seed{s}' --solved solved \
        --seeds 0 1 2 3 4 --out ./out/battery-$name.json --quiet
    done
    $JEPA_MAIN -m experiments.battery --battery out/battery-l64m-infonce.json --against out/battery-lsmall-infonce.json \
      --twin out/battery-l64m-classes.json out/battery-lsmall-classes.json \
      --j08 battery-j08-infonce.json battery-j08-classes.json --out ./out/gate-g9.json

The J08 batteries are computed on Terminus (command in [battery-j08.md](battery-j08.md)).

## Checks

    PYTHONPATH=<checkout with M1's core_scale> JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_battery.py

`PYTHONPATH` is needed only until M1 is on main. A planted perfect reader scores 100 on every cell and passes the gate
against a planted reader of the end facts; the reader of the end facts passes against nothing. Every outcome of the rule
has a test, as do the reasons for no verdict, the leakage check, the corpus, and a very small scale checkpoint from
end to end. Every lazy reader's score in every eval cell equals J08's `lazy_of` on the same cards, with one documented
exception below. The J08 checkpoints reproduce the saved J08 answers at every K, when they are present, all but a few
near-ties (bound: 0.02 % of the texts). J08 saved them from a GPU run; on CPU 2 to 8 of about 78,000 differ, also at K = 4.

### Where the battery's numbers are not J08's, on purpose

Checked on 2026-12-31 against `.data/core/measures_seed<s>.json`, five seeds: 34 cells per seed with the same sizes
as J08; 530 of 550 (seed, eval cell, reader) lazy scores equal to J08's; all sub-cell scores equal; the average vector
equal on every cell. The 20 that differ are all `word_bag_kind` on an "of" cell, and they differ because of J07, not
the battery: `solved_toddler.lazy_of` returns `word_bag_kind` as `lazy_scores(same_kind + here)[level, split]`, the
reader's score on the whole split, and on a test split "of" questions are always right, so J08 prints 1.0000 there.
The battery scores the reader on the cell's own texts (0.24 to 0.30 on the new object-side "of" cell). No bar changes:
the coin is 1.0 on every "of" cell. Two more places where J08's lazy numbers are the split's, not the cell's, are the
`train` cells (J07's `lazy_of` fits in place on a train split, so a train sub-cell shows its own fit) and the J08
sub-cells (their `lazy` entry is the parent cell's score). Train cells and sub-cells decide nothing; both are kept in
the JSON with the battery's own per-cell numbers.

## Review

### M5R, 31 December 2026: Claude standing in for the GPT lane (exhausted until 5 January)

`orch/handbacks/M5R-battery-plan-review.md`, by reading only. **VERDICT: REJECT**: "the gate cannot be passed as
written; apply changes 1-8 and re-check before the first 64M score". The first gate asked for cells to be won that
nobody could win, let a paraphrase reader pass and made the chain gain optional. It is replaced by the rule above.

### The rework (M5C, finished by M5CL, 31 December 2026; Claude Sonnet)

| # | Change | Where it is |
|---|---|---|
| 1 | `end_facts` out of the bar on triples, in on `test_longer` | `lazy_in`; "Controls and the bar"; `test_j08_infonce_verdicts_are_the_known_ones` |
| 2 | "of" cells are a floor | `floor only` in the JSON; "of" cells are in the floor list only |
| 3 | A recombination gain is required | outcome (3); a new-wording gain alone is outcome (5) |
| 4 | No loss on known forms | outcome (2) |
| 5 | Same data per seed | "Same data per seed"; `check_corpus`, `check_leakage` |
| 6 | Checkpoint rule | "The checkpoint rule"; `final step` |
| 7 | One arm, one K | InfoNCE at K = 4; `gate_blockers` |
| 8 | One rule, every outcome | the paragraph; `test_every_outcome_of_the_rule` |
| 9 | No-teacher rule, numeric | the twins' difference above zero; outcome (4) |
| 10 | Core against core | `--against`, `--twin`; `test_the_gate_on_two_planted_batteries` |
| 11 | Fewer seeds or a missing checkpoint | outcome (1); `missing seeds`; the table's first line |

Added beyond the eleven changes, both stricter: "teacher's gain" is its own outcome and does not pass, and the floor
includes `3 | test_longer` and `2 | test_wording | of`. The review of this reworked gate follows below (M5CLR).

### M5CLR, 31 December 2026: the lead, on a GLM model

`orch/handbacks/M5CLR-gate-review.md`, on the gate text. **VERDICT: APPROVE WITH CHANGES**, two changes, written by
M5G (Claude Sonnet) before any 64M score. Nothing had been scored on a 64M core.

| # | Change | Why | Where it is |
|---|---|---|---|
| C1 | The small reference is a scale core of J08's width, depth and heads, trained like the 64M core (same trainer, corpus, sampler, batch, budget, loss). J08's cores are information only | J08's cores were trained with another recipe (level-weighted batches of up to 256), so the old comparison could not separate size from recipe | `GATE_REFERENCE`, `gate_blockers`, `--j08` |
| C2 | `2 \| test_wording \| on` and `3 \| test_wording` join the floor | G9 asks about new forms as well as longer chains; as written, a core that lost them could pass. Makes a pass harder | `GATE_FLOOR` |

The thresholds of the cells did not move.

### M5G applied, checked 1 January 2027: the lead, on a GLM model

`experiments/battery.py`, `tests/test_battery.py` (22 passed in the worktree) and this plan. **VERDICT: APPROVE.**
C1 and C2 are in as written; the thresholds of the cells did not move. Left as it is, and known: the gate checks
size, K, steps, batch, corpus, arm and the last step of the four batteries, not rate, dropout, weight decay or
precision, which are the trainer's defaults for all twenty fits. The trainer names its last checkpoint
`ckpt_00040000.npz` (eight digits).
