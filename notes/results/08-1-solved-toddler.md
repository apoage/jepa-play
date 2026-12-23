# Idea 08, test 1, result: the toddler who never went to school

**A few matrix solves get through association and stop there. At level 2 the toddler names one of the two objects in the scene, but it is
mostly the same one whichever side is asked. At level 3 it says "left" to nearly everything.**

Corrected on 2026-12-23 after a review: an earlier version said that the toddler "flips a coin" at level 2, and compared one cosine with the wrong
average. The scores, the kill rule and the claims did not change.

2026-12-23. Teacher: EmbeddingGemma 2, text only. Code: `jepa_play/solved.py`, script: `experiments/solved_toddler.py`.
All numbers, seeds, penalties and the teacher record: `08-1-solved-toddler.json`.

**Kill rule: passed.** On level 1 in unseen wordings both ways through the model score 100 % in all five seeds, the average vector 4.8 %. The cosine to the
right answer is 0.993 and 0.999 against 0.927. "Average vector" always means the average of the answers of that level alone. This shows that teacher and pipeline work. It is not an achievement: counting words also gets 100 %.

**Claims about relations or deduction: none.** The rule asked for a score above the strongest lazy player on unseen combinations or longer chains.
All eight comparisons are below it.

The rules were in the script before the first real score, and only 64 numbers decide.

## How it works

Teacher vectors are averaged over the training wordings of a card and shrunk by PCA to 64 numbers. Two ridge solves do the rest:

- **step:** the teacher's own vector of the question -> 64 numbers -> answer vector. Is the step from question to answer a straight line?
- **toddler:** cheap features (words, and ordered pairs of words at most five apart) -> the same 64 numbers -> answer vector.

The answer is the closest of all 24 different answers, by cosine after subtracting the average training answer. One model serves all levels, and each level weighs the same.

## The main table

Percent right, mean ± standard deviation over five seeds, one question text at a time.

| Cards | step | toddler | Strongest lazy player | Average vector | Commonest answer | Shuffled answers, step / toddler | Nearest training question, teacher / cheap features |
|---|---|---|---|---|---|---|---|
| 1, new wording | 100 ± 0 | 100 ± 0 | 100, word counter | 4.8 | 4.8 | 4.1 / 4.1 | 100 / 100 |
| 2, new pair, "what is on the left?" | 51.6 ± 0.2 | 52.8 ± 1.3 | **60.6**, word counter | 5.4 | 5.2 | 4.9 / 5.4 | 24.7 / 46.6 |
| 2, new object and side, "on the left?" | 41.1 ± 0.9 | 37.2 ± 1.4 | **50**, coin flip | 2.5 | 1.7 | 4.1 / 3.8 | 17.1 / 8.0 |
| 2, new pair, "left of the ball?" | 44.2 ± 0.8 | 43.2 ± 2.4 | 100, name the other one | 5.4 | 5.2 | 4.7 / 5.5 | 8.8 / 2.8 |
| 2, new object and side, "left of the ball?" | 35.5 ± 1.3 | 29.4 ± 4.3 | 100, name the other one | 2.5 | 1.7 | 3.9 / 3.8 | 22.5 / 16.2 |
| 3, new triple | 32.1 ± 0.5 | 33.4 ± 0.2 | **66.7**, one fact | 33.3 | 33.3 | 33.3 / 33.3 | 8.2 / 45.3 |
| 3, longer chains | 33.3 ± 0.3 | 33.4 ± 0.2 | **87.9**, end facts | 33.3 | 33.3 | 33.4 / 33.3 | 29.5 / 40.3 |

The milder split, where only the wording is new (its cards were in training):

| Cards | step | toddler | Word counter | Nearest training question, teacher / cheap features |
|---|---|---|---|---|
| 2, "on the left?" | 51.0 ± 0.9 | 52.0 ± 0.5 | 59.0 | 61.4 / 70.6 |
| 2, "left of the ball?" | 44.1 ± 1.9 | 46.9 ± 1.4 | 100 | 69.0 / 86.4 |
| 3 | 31.6 ± 2.6 | 28.8 ± 2.8 | 33 | 34.1 / 64.6 |

The paired comparison that decides, toddler or step minus the strongest lazy player, in points with the 95 % interval over five seeds:

| Cards | step | toddler |
|---|---|---|
| 2, new pair, "on" | -9.0 (-9.6 to -8.3) | -7.8 (-9.4 to -6.3) |
| 2, new object and side, "on" | -8.9 (-10.0 to -7.8) | -12.8 (-14.5 to -11.1) |
| 3, new triple | -34.6 (-35.2 to -33.9) | -33.3 (-33.5 to -33.0) |
| 3, longer chains | -54.6 (-56.0 to -53.1) | -54.5 (-56.2 to -52.8) |

## What is really answered

- **Level 2 beats its shuffles easily (52 against 5 %), and that means only one thing: it knows which objects are in the scene.** It names one of the two
  objects in 99 to 100 % of the unseen cards.
- **The 50 % is not a coin flip. It hides a favourite.** The toddler mostly names the same object of a pair, whatever is asked. That scores 50 % too,
  because each object is the right answer half of the time. The step has weaker favourites, but it hardly reacts to the asked side either (table below).
- **A held-out object and side is worse than 50 %.** A reason that fits: in training that object was never on that side. If it is the right answer,
  the step gets 29.0 % and the toddler 15.4 %; if the other object is, 54.5 and 61.2 %. This was looked at afterwards and does not prove the cause.
- **"What is left of the ball?" is below 50 %:** more often than not it answers "ball", the object named in the question.
- **Level 3 is close to a constant answer.** On new triples the toddler says "left" to 88 % (75 to 95 % by seed), the step to 70 % (62 to 78 %).
- **The cosine hides all of this.** On new triples the toddler's cosine to the right answer is 0.938, which sounds good. The average of the level 3
  answers gets 0.947 without reading anything; that player is told the level. The average over the answers of all levels gets 0.924, and the toddler is above that one.

Level 2, "what is on the left?", new pairs. Looked at afterwards, decides nothing. Mean of five seeds, lowest to highest seed in brackets:

| | step | toddler | simulated coin | perfect reader |
|---|---|---|---|---|
| answers that are the favourite of their pair | 73 % (70-80) | 90 % (88-95) | 54 % | 50 % |
| answer changes when the opposite side is asked, same scene and wording | 16 % (14-17) | 14 % (10-18) | 50 % | 100 % |
| the same, only where the scene text is also letter for letter the same | 8 % (7-10) | 12 % (9-15) | 50 % | 100 % |

The last row is there because the two questions of a scene may state the fact in mirrored form. About half of the texts remain in it.

**Nearly all that lies above 50 % on these cards comes from a quirk of the cards.** Eight combinations of object and side are held out, so in training those objects
lean to their other sides. Percent right, looked at afterwards:

| Level 2, new pair, "on" | Word counter | step | toddler | Squares and products (follow-up) |
|---|---|---|---|---|
| scene without such an object | 50.1 | 50.3 | 50.0 | 51.6 |
| scene with one | 67.9 | 52.6 | 54.8 | 62.5 |

So the bar of 60.6 is this quirk too. Without such objects the bar is 50 %, and the step and the toddler are at it. Squares and products stay
1.6 points above it (0.5 to 2.7, all five seeds): too little to call it reading the relation, and not a planned test.

"Cannot tell" cards apart. A third of the cards have this answer, and saying "left" to everything gets 50 % of the others.

| Level 3 | step | toddler | One fact | End facts |
|---|---|---|---|---|
| new triple, answer left or right | 41.5 ± 2.1 | 49.9 ± 0.4 | 100 | 100 |
| new triple, cannot tell | 13.3 ± 5.2 | 0.5 ± 0.5 | 0 | 100 |
| longer, answer left or right | 44.4 ± 1.7 | 49.7 ± 0.1 | 100 | 100 |
| longer, cannot tell | 11.1 ± 3.9 | 0.6 ± 0.5 | 0 | 63.6 |
| longer, cannot tell, both end facts agree | 11.0 ± 3.7 | 0.4 ± 0.5 | 0 | 0 |

The end facts are the whole task for a triple, so they are no shortcut there and not part of the bar.

## More numbers do not help

| Numbers kept | Level 1 | Level 2, new pair, "on" | Level 3, new triple | Level 3, longer |
|---|---|---|---|---|
| 16, step / toddler | 91.7 / 94.3 | 44.6 / 45.2 | 21.0 / 21.3 | 29.4 / 24.0 |
| 64, step / toddler | 100 / 100 | 51.6 / 52.8 | 32.1 / 33.4 | 33.3 / 33.4 |
| 256, step / toddler | 100 / 100 | 51.4 / 52.8 | 32.3 / 33.4 | 33.5 / 33.3 |
| all 768, step / toddler | 100 / 100 | 51.4 / 52.8 | 32.4 / 33.4 | 33.6 / 33.4 |

64 numbers keep 99.6 % of the variance of the averaged questions. Shrinking to 64 is not what breaks it.

Averaging the teacher's vector over the wordings of the test question as well ("step, averaged" in the JSON) does not help: 53.2 % on "on the left?" and
41.6 % on "left of the ball?" for new pairs, 33.4 % on new triples, 33.6 % on longer chains.

**Without the teacher** (cheap features straight to the answer vector) the same kind of solve gets 99.6 % on "left of the ball?" for new pairs, 53.2 % on "on the
left?", 47.4 % on new triples and 33.8 % on longer chains. So for these cards the way through the teacher's averaged map loses something the features had.

## Follow-up, written after the results were known (decides nothing)

Failing even at "name the other object" was suspicious, because that needs no relation. Is it the recipe or the straight line? Only the `step`, on all 768
numbers (squares: on 64). Penalty chosen by score on the tune cards.

| Fit | 2, new pair, "left of the ball?" | 2, new pair, "on the left?" | 2, new object and side, "on" | 3, new triple | 3, longer |
|---|---|---|---|---|---|
| averaged over wordings, as planned | 48.3 ± 2.9 | 50.7 ± 1.6 | 40.5 ± 0.6 | 32.4 ± 0.6 | 33.5 ± 0.4 |
| single question texts | 78.8 ± 0.7 | 51.6 ± 0.6 | 39.5 ± 1.8 | 35.7 ± 0.6 | 33.9 ± 0.4 |
| single texts, one map per level | **96.9 ± 0.2** | 52.5 ± 0.6 | 38.3 ± 1.5 | 37.3 ± 0.6 | 34.3 ± 0.3 |
| single texts, squares and products too | 54.7 ± 3.1 | 57.9 ± 0.8 | 15.2 ± 1.0 | 36.0 ± 0.9 | 34.3 ± 0.5 |
| strongest lazy player | 100 | 60.6 | 50 | 66.7 | 87.9 |

- **The failure at "left of the ball?" is the recipe.** Averaging the wordings and sharing one map cost most of it. The teacher's vector does hold it.
- **The failure at "on the left?" and at level 3 is not repaired by any of these.** No penalty out of nine lifts a straight line above 54 % on new pairs,
  or its mean above 38 % on new triples (one seed reaches 38.2), even when it is picked on the test cards.
- The level 2 map wants the weakest penalty tried (1e-8) in four of five seeds, so an even weaker one was not ruled out.

## What this means for the next step

- **Beating this toddler is not enough.** It lies below the lazy players on every unseen combination, and on level 3 also below the nearest training question by cheap features. A trained
  core (J08) must be held against the lazy players as well.
- **We cannot say that the teacher lacks the relation.** Tested were a straight line and one mild curve. A trained network may still find it.
- **Report level 2 cards without a leaning object apart.** There 50 % is the bar and a favourite does not pay. Also report how often the answer changes with the asked side.
- **Do not average away the wording without checking.** The averaged target is what the plan asked for, and it is the weaker choice here.
- The guess in idea 08 was "association is easy, relations are partly linear, deduction breaks". We saw the first and the last, but no linear relation.

## The 15 questions

1. **Is the new part running?** Yes: shuffled answers drop level 1 from 100 to 4 % and level 2 from 52 to 5 %. At level 3 it makes no difference, which is the result.
2. **Is the cause proven?** For "left of the ball?" partly: changing only averaging moves it from 48 to 79 %. For the rest no cause is claimed.
3. **Does the test measure the model that will be used?** Yes. The saved model gives the saved predictions again (seed 0, largest difference 1.5e-8).
4. **Five seeds, how many variants?** One planned recipe at four sizes. Six more fits in the follow-up, which decide nothing.
5. **Can the test fail and pass?** A made-up teacher that holds the answer scores 100 % on all cells for `step` and passes. A random one fails the kill rule through `step`.
   Its `toddler` still gets 100 % on level 1, which is why the rule needs both.
6. **What does a lazy answer score?** In the tables. The lazy players win from level 2 on.
7. **Did the thing we care about move?** Top-1 per kind of question is measured directly, with what is answered.
8. **Suspiciously round numbers?** 100 % at level 1 means the level is easy. 33.3 % at level 3 hid a nearly constant answer, and about 50 % at level 2 hid a favourite per pair.
9. **Is the signal correct and learnable?** The answers were checked by a second solver in J06, and reading the facts solves every card.
10. **Could the answer be in the input?** At level 1 the cue is; at level 2 both objects are. That is why the lazy players are the bar.
11. **Does the guard look at the real path?** All 37,886 test vectors of seed 0 were replaced by noise and the real script fitted the same model, bit for bit.
12. **How much different data?** 255,003 different texts over five seeds. Level 1 has the same 21 pairs in every seed, and all seeds share 20 objects and the wordings.
13. **Is the old number still valid?** Lazy scores were computed again on the same cards.
14. **What if something is missing?** Without the cached teacher vectors the script stops.
15. **Did the run finish?** Yes, all five seeds.

## Limits

- **Pairs of words cannot join the question to the scene.** The cheap features may be too poor for "on the left?" whatever the teacher holds. The `step` row does not have this excuse.
- Level 1 has no tune cards, so three of its 14 training wordings choose penalties and are not fitted.
- One prefix, one teacher, one short made-up world. The intervals say how the cards vary, not how other worlds would do.
- The GPU vectors agree with the CPU ones for 12 texts of all lengths (largest difference in one number 9e-8).

## Run it again

`embed --seed 0..4` on the GPU with the flags of `notes/teacher-gpu.md`, in this order and one per call. Then `measure --seed 0..4`, `again --seed 0..4`,
`look --seed 0..4` (the parts marked "looked at afterwards") and `combine` on the CPU. `check` runs the two made-up teachers. For the next steps, `.data/solved/` (not tracked) holds `model_seed<s>_k<16|64|256>.npz`, read with
`solved.load_model`, and `predictions_seed<s>.npz` (k = 64) with texts, card numbers in `make_ladder(seed)`, splits, right answers and both predicted vectors.
