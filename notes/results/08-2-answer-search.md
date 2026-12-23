# Idea 08, test 2, result: search by the answer or by the question?

**On unseen combinations in known sentence forms, searching with the predicted answer beats searching with the question, by 56 points at level 2 and 64 at level 3. But this is the
core answering, not the archive helping: there are only 24 different answers, the core learned exactly these, and a plain classifier that looks up its word shows no
clear difference.**

**Question search breaks on twin cards: the same objects, placed differently. At level 3, with all twins stored, it is as bad among 100 cards as among 10,000. Without twins it
is good in a small archive (96 % among 100 cards), but then size alone hurts it too (56 % among 10,000).**

**The core says "dunno" well when an answer is removed, in sentence forms it knows. So does the plain classifier with a confidence of its own; no gain from the vector is shown.
In a new form the core is confidently wrong, and its confidence does not notice.**

2026-12-23. Text only, no training. Code: `jepa_play/archive.py`, script: `experiments/answer_search.py`. All numbers: `08-2-answer-search.json`.
The rules were in the script before the first real search. After an outside check two statements were corrected (job `settle`): the classifier did have a confidence, and the size columns
mixed size with twins. Both are marked below; neither touches the kill rule.

**Kill rule: passed.** Main arm minus the better question baseline on `test_combination`, largest archive: 56.2 points (95 % interval 55.0 to 57.3) at level 2, 63.8 (56.5 to 71.1) at
level 3. So the advice is not "use plain RAG". It is not "search by predicted answer" either: nothing here needed an archive.

**Claim "searching adds something to classifying": no.** Main arm minus plain classifier: 0.0 (-0.2 to 0.3) and 7.6 (-18.0 to 33.1).

## What was searched

An entry is a stored card: its question in one sentence form known from training, its answer, a source and a date. One archive per level, so every distractor is a card of the same kind.

| Level | Sizes | Different answers |
|---|---|---|
| 1 | 21, all there are | 21 |
| 2 | 100, 1,000 and all, 2,824 to 2,836 by seed. There are not 10,000 | 20 |
| 3 | 100, 1,000, 10,000. The ladder has 1,740; 8,260 more were made with the same card code and embedded | **3** |

**10,000 cards are not 10,000 answers.** For search by predicted answer the big archive is still 20 or 3 points, each stored many times, so its score cannot change with the size. The largest
honest archive of different answers has 24 entries.

**The size columns below do not show size alone.** The small archives are drawn at random from the largest one, so they also hold fewer twins: at level 3 on average 0.1 per question among
100 cards, 0.8 among 1,000 and 8.2 among 10,000; at level 2 0.3, 3.7 and 10.5. "Size or twins?" below takes the two apart.

Three situations: the question's own card is **stored** in another text (the best case for question search); it is **not stored** but others with the same answer are; every entry with the
right answer is **removed**.

Main arm: InfoNCE, chosen by J08's tune score (99.1, sigreg 96.3, mse 94.6). It was also known to be the best on J08's test cards; the choice uses tune alone.
Question baselines: teacher vector of the question against answer vectors, the same against stored question vectors, and words and word pairs against stored questions. The best one counts in each seed.

## The main table

Percent right on `test_combination`, own card stored, mean ± standard deviation over five seeds.

| Searched with -> in | Level 2: 100 | 1,000 | all | Level 3: 100 | 1,000 | 10,000 |
|---|---|---|---|---|---|---|
| **infonce -> answers** (main) | 100 | 100 | **100.0 ± 0.1** | 97.4 | 97.4 | **97.4 ± 5.8** |
| mse -> answers | 99.7 | 99.7 | 99.7 ± 0.5 | 86.7 | 86.7 | 86.7 ± 15.2 |
| sigreg -> answers | 100 | 100 | 100.0 ± 0.0 | 88.5 | 88.5 | 88.5 ± 13.8 |
| J07 toddler -> answers | 41.9 | 41.9 | 41.9 ± 1.5 | 33.4 | 33.4 | 33.4 ± 0.2 |
| J07 step -> answers | 44.0 | 44.0 | 44.0 ± 0.5 | 33.7 | 33.7 | 33.7 ± 0.5 |
| question -> answers | 42.5 | 42.5 | 42.5 ± 0.4 | 33.3 | 33.3 | 33.3 ± 0.4 |
| question -> questions | 81.6 | 52.3 | 43.8 ± 0.9 | 92.5 | 64.6 | 29.6 ± 0.4 |
| question words -> question words | 13.5 | 22.8 | 29.9 ± 0.6 | 36.0 | 34.7 | 33.5 ± 0.4 |
| plain classifier, word looked up | 99.9 | 99.9 | 99.9 ± 0.2 | 89.8 | 89.8 | 89.8 ± 18.0 |
| random entry | 5.9 | 5.1 | 5.0 | 34.0 | 33.4 | 33.3 |

Main arm minus the best question baseline, in points, archives as drawn (small ones with few twins). Only the largest size on new combinations decides; the rest is shown beside it.

| Cards | 100 entries | 1,000 | largest |
|---|---|---|---|
| 2, new combination | 18.4 (16.7 to 20.1) | 47.6 (45.9 to 49.4) | **56.2 (55.0 to 57.3)** |
| 3, new combination | 4.8 (-2.9 to 12.6) | 32.7 (24.1 to 41.4) | **63.8 (56.5 to 71.1)** |
| 2, new wording | -5.5 (-16.6 to 5.5) | 21.1 (10.6 to 31.7) | 35.2 (25.1 to 45.3) |
| 3, new wording | **-16.6 (-32.0 to -1.2)** | 6.8 (-6.3 to 19.9) | 42.8 (26.2 to 59.4) |
| 3, longer chains | **-29.8 (-54.2 to -5.4)** | -1.8 (-26.1 to 22.6) | 28.8 (5.5 to 52.1) |

- **With few stored cards and hardly any twins, question search is good,** if the card itself is stored. It needs no training and copes with new wordings and longer chains.
- If the own card is not stored, question search gets 37 % at level 2 and 26 % at level 3 at the largest size, and the core stays where it was.
- **Predicting is not enough by itself.** The solved toddler and step also predict an answer vector, and at the largest size they are no better than question search.

### Why question search fails in a big archive (looked at afterwards, decides nothing)

What the nearest stored question is, new combinations, largest archive, own card stored:

| | its own card | another question, same facts | same objects, other facts | other objects |
|---|---|---|---|---|
| level 2 | 11 % | 33 % | 43 % | 13 % |
| level 3 | 5 % | 4 % | 80 % | 11 % |

It finds the right objects and loses who is where. "The star is left of the ball" and the reverse are near neighbours for the teacher.

### Size or twins? (added after the outside check, decides nothing)

A twin is a card with other facts about the same objects. For each question an archive of a fixed size was filled with all its twins, or with none; its own card is always there.
Question -> questions, percent right, mean of five seeds:

| Cards | Twins stored | 100 | 1,000 | largest |
|---|---|---|---|---|
| 2, new combination | all (10.5 per question) | 55.3 | 47.6 | 43.8 |
| | none | 83.5 | 56.1 | 46.0 |
| 3, new combination | all (8.2 per question) | **29.9** | **29.8** | **29.6** |
| | none | **95.9** | **80.6** | **56.3** |

- **Level 3, twins alone are enough.** With all twins stored the size makes no difference: 100 minus 10,000 is 0.3 points (-0.2 to 0.8). At 100 cards, taking the twins away brings 66.0 points
  (63.6 to 68.4). The ladder's own 1,740 cards show the same: 29.4 % with 4.8 twins, against 54.2 % for 1,740 cards drawn from the 10,000 with 1.4 twins.
- **But size hurts too.** Without twins, 100 minus 10,000 is still 39.6 points (35.1 to 44.2).
- **At level 2 size is the larger part.** In the full archive the twins cost only 2.2 points (0.9 to 3.4); without them, going from 100 to all cards costs 37.5 (35.3 to 39.7). Cards with the
  same facts and another question stay in this count. Hiding them too gives 57.9 at level 2 and 61.1 at level 3 in the largest archive.
- **The core stays ahead in the deciding cells without twins:** by 54.0 points (52.0 to 56.0) at level 2 and 41.1 (29.2 to 53.0) at level 3, largest archive. Compared with question -> questions only;
  the other two baselines were not run without twins.
- In new wordings and longer chains at level 3 without twins, no lead is shown at 10,000: 5.4 (-10.3 to 21.0) and 14.6 (-9.3 to 38.5).
- In a level 3 archive of 100 without twins there is no lead either (1.5, -7.2 to 10.2); with all twins it is 67.5 (60.0 to 75.0).

These cards are built from twins, so ordinary text collections may be kinder to question search.

## The 24 bare answers: searching is classifying

One archive with every answer once. For all three trained arms the nearest entry is the answer picked in J08 in 100 % of the texts, by construction. Scores are J08's scores.

A vector also gives a distance. The classifier has something like it too, its outputs, and "The fee" compares them. InfoNCE's similarity to the nearest entry, right answer there / removed: level 2, new combinations 0.99 / 0.12, level 3 0.97 / 0.00.
The solved toddler: 0.73 / 0.69 and 0.51 / 0.49, so its distance says nothing there. At level 1 it does (1.00 / 0.20).

## The fee: +1 right, 0 dunno, -3 wrong

A staircase from similarity or gap to a stated chance of being right is fitted on tune cards, half stored and half removed, and the player answers above 75 %. Always "dunno" scores 0.

**Claim "knows when to say dunno": passed, in known sentence forms only.** Mean of stored and removed (the best possible is 0.5): 0.498 (0.496 to 0.500) at level 2 and 0.423 (0.214 to 0.633)
at level 3, all question baselines about 0. By seed at level 3: 0.50, 0.50, 0.50, 0.12, 0.50. Seed 3 is the core that is only 87 % right, and there its confidence is poor too.

Largest archive. "Named" is the share of texts with an answer instead of "dunno"; for removed answers each of them is a mistake.

| Cards | | infonce: right | named | fee | classifier: right | named | fee | question -> questions: named | fee |
|---|---|---|---|---|---|---|---|---|---|
| 1, new wording | stored | 99.0 | 95.1 | 0.95 | 98.1 | 95.6 | 0.94 | 93.7 | 0.91 |
| | removed | | 0.0 | 0.00 | | 0.3 | -0.01 | 8.1 | -0.24 |
| 2, new combination | stored | 100 | 99.7 | 1.00 | 99.9 | 99.9 | 1.00 | 0.0 | 0.00 |
| | removed | | 0.0 | 0.00 | | 0.0 | 0.00 | 0.0 | 0.00 |
| 3, new combination | stored | 97.4 | 96.7 | 0.91 | 89.8 | 77.4 | 0.74 | 0.0 | 0.00 |
| | removed | | 2.2 | -0.07 | | 1.0 | -0.03 | 0.0 | 0.00 |
| 2, new wording | stored | 86.5 | 96.9 | 0.48 | 81.7 | 92.0 | 0.48 | 0.0 | 0.00 |
| | removed | | **12.3** | -0.37 | | 10.9 | -0.33 | 0.0 | 0.00 |
| 3, new wording | stored | 79.0 | 80.2 | 0.32 | 67.4 | 67.4 | 0.00 | 0.0 | 0.00 |
| | removed | | **13.8** | -0.41 | | 16.8 | -0.50 | 0.0 | 0.00 |
| 3, longer chains | stored | 62.3 | 75.0 | **-0.25** | 38.5 | 47.8 | -0.54 | 0.0 | 0.00 |
| | removed | | **26.3** | **-0.79** | | 25.5 | -0.77 | 0.0 | 0.00 |

- **The classifier's columns were corrected.** An earlier version of this page said J08 had kept no confidence for it. That was wrong: J08 saved its 24 outputs per text. They now go through
  the same staircase and tune cards (log odds of its word, or the gap to the second). It also says "dunno" if its word is not in the archive. Without this confidence it named a removed
  answer in 10.2 % of the new triples, not 1.0 %, and its mean fee there was 0.14, not 0.35.
- **So no gain from the vector's confidence is shown.** Mean fee of stored and removed, infonce minus classifier, new combinations: 0.000 (-0.004 to 0.005) at level 2, 0.07 (-0.32 to 0.46)
  at level 3. In the new wordings and longer chains all intervals include zero as well. The seeds differ a lot, so a real difference could be hidden at level 3. (Added afterwards, decides nothing.)
- Question search says "dunno" to nearly everything at levels 2 and 3 in a big archive. That is the right decision for a player that is right less than half of the time.
- mse and sigreg answer less at level 3 (named 62 and 77 % of the stored ones) and get 0.57 and 0.68 there.
- **On longer chains always saying "dunno" would be better than the core.** On new wordings, stored and removed together, the mean fee is near zero (0.05 and -0.05).

### Stated confidence against real accuracy

InfoNCE, largest archive, half stored and half removed, five seeds together: texts, and percent right.

| Stated | 2, new combination | 3, new combination | 2, new wording | 3, new wording | 3, longer chains |
|---|---|---|---|---|---|
| under 25 % | 57,689: 0 | 22,883: 0 | 42,313: 2 | 21,829: 9 | 28,127: 11 |
| 25 to 50 % | | 441: 45 | | 649: 37 | 1,773: 22 |
| 50 to 75 % | | 351: 63 | | 436: 48 | 908: 24 |
| 75 to 90 % (mean 78) | | 3,108: 77 | | 3,210: **34** | 4,304: **21** |
| 90 to 99 % (mean 91) | | 1,309: 92 | | 1,391: 86 | 2,588: **25** |
| over 99 % | 57,335: 100 | 18,708: 100 | 50,903: **77** | 15,685: **79** | 24,700: **57** |

Honest where the cards are like the tune cards, far too sure elsewhere.

## New sentence forms: does the confidence notice?

**No, not at level 2.** Form 4 ("on the left is the A, on the right is the B.") is new in seeds 0, 1, 3 and 4. InfoNCE, own card stored:

| | right | stated | named | fee |
|---|---|---|---|---|
| level 2, form 4 | 11 % | **92 %** | 92 % | **-2.40** |
| level 2, all other new forms | 98 % | 98 % | 98 % | 0.92 |

- With the right answer removed, form 4 still names something in 83 % of the texts: the core points at the wrong object, and that one is in the archive.
- Looked at afterwards: a right answer has a higher similarity than a wrong one in 56, 50, 55 and 53 % of pairs in these seeds; 50 % would say nothing. So no other threshold on it would help much.
- At level 3 it notices a little: 69, 64, 69 and 56 % by similarity, 76, 72, 70 and 70 % by gap (seeds 1 to 4; seed 0 makes no mistakes).
- Distance shows whether the predicted answer is in the archive. It does not show whether the question was read correctly.

## What this means

- **This test cannot show that search by predicted answer is useful.** The facts are in the question and the core knows all the answers. A real test needs answers that the core
  never saw and must fetch from the archive.
- Where cards are few, stored, and not twins of each other, plain question search is the cheap and good choice.
- The fee works as a rule, but a threshold is only as good as the cards it was set on. Tune cards should hold sentence forms that are new to the core.

## The 15 questions

1. **Is the new part running?** The nearest entry and the gap agree with a slow search in a test. The vectors give J08's saved answers again.
2. **Is the cause proven?** That twins break question search at level 3 was tested by putting them in and taking them out at a fixed size. Size is a second cause. For form 4 no cause is claimed.
3. **Does the test measure the model that will be used?** Yes, J08's saved vectors. Level 1 tune vectors had not been saved and were computed from the saved models.
4. **Five seeds, how many variants?** One plan; `look` and `settle` came later and decide nothing. Tune chose centring for the question baselines and similarity or gap for everyone.
5. **Can the test fail and pass?** Made-up predictions, five seeds: right answers plus noise pass; the same dealt to other questions fail and are always "dunno".
6. **Lazy answers:** random entry, always "dunno" (0) and the plain classifier are in the tables. J08 has the lazy readers.
7. **Did the thing we care about move?** Top-1 did. The use of an archive was not shown.
8. **Suspiciously round?** 100 % at level 2 is J08's 100 %. A best fee of 0.5 is the ceiling when half the answers are gone. 33 % at level 3 for the J07 toddler is mostly "left".
9. **Is the signal correct?** The answers of the extra triples were checked by a second reader in a test; those of extra longer chains come from the card code alone.
10. **Is the answer in the input?** Yes at levels 2 and 3, that is the main limit.
11. **Real path?** The thresholds do not move when test cards are changed (test), and no new sentence form is stored (test).
12. **How much different data?** About 43,500 texts per seed, but 24 answers.
13. **Old numbers valid?** Bare-archive scores equal J08's. In the archives per level they are up to 8 points higher, because answers of other levels are not there to be named.
14. **Missing things?** Missing files stop the script.
15. **Finished?** All five seeds.

## Limits

- **The classifier may name all 24 answers, search only those of its level.** This changes nothing on new combinations. With the level's answers only, it rises from 81.7 to 85.4 % (level 2, new
  wording), 67.4 to 70.7 (level 3, new wording) and 38.5 to 41.5 (longer chains).
  On longer chains infonce is then still ahead in top-1, by 20.9 points (1.5 to 40.2). That is one of many cells looked at afterwards, and both are poor there.
- The question vectors use the teacher's prefix for sentence similarity. The outside check tried the search, question answering and document prefixes on seed 0 (1,000 texts per level):
  question -> questions reached at most 49.5 % instead of 44 at level 2 and stayed at 28 to 30 % at level 3. Not repeated here.
- The script as it was before the first results was not kept, so its first sha256 cannot be checked by others.
- Half of the tune cases have the answer removed. Another share would move the thresholds.
- About 5 % of the texts were left out, because they are letter for letter the stored text of their card.
- Removing an answer makes the archive smaller: by about 5 % at level 2, by a third at level 3.
- Question search used the single nearest card. Voting among several was not tried.
- Source and date are stored, but nothing uses them yet.

## Run it again

`embed --seed 0..4` on the GPU as in `notes/teacher-gpu.md`, one per call. Then on the CPU `measure --seed 0..4`, `look --seed 0..4`, `settle --seed 0..4` and `combine`. `check --seed 0..4`, then `check`, runs the
made-up predictions. `.data/answer_search/named_seed<s>_level<l>.npz` (not tracked) holds what each player named and its stated confidence per text, for the largest archive.
