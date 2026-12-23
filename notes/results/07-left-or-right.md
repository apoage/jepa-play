# Idea 07, result: left or right

**The row "3 fails, 4 works on pictures" applies: the side is in the teacher's picture vector, but plain comparison with captions misses it, so
the student needs a small trained head.**

2026-12-23. EmbeddingGemma 2 on an RTX 3090, text matches published vectors, **picture path partly verified**. Script:
`experiments/left_or_right.py`. All numbers, seeds, versions and teacher records: `07-left-or-right.json`.

**Kill rule: passed, the teacher may be used for pictures.** The rule: on 768 pictures, the probe must beat all 40 of its own shuffled runs in
at least 4 of 5 seeds, for left vs right and for top vs bottom. Both did so in 5 of 5. "Usable" here means "a trained probe finds the side
well above chance", no more. It is right 80.4 % of the time on left vs right, where raw pixels are right 100 %.

| Seed | left vs right | highest shuffle | top vs bottom | highest shuffle |
|---|---|---|---|---|
| 0 | 84.4 | 60.6 | 76.2 | 71.9 |
| 1 | 82.5 | 64.4 | 93.8 | 71.2 |
| 2 | 79.4 | 66.2 | 91.2 | 71.2 |
| 3 | 80.0 | 60.6 | 80.6 | 58.8 |
| 4 | 75.6 | 66.9 | 85.0 | 57.5 |

The rule was written before this run, but after a reviewer had seen almost equal vectors for one red ball at left and at right. That hint is
right about the cosine (0.993 on average here) and did not predict the probe.

Two more rules were fixed in the script before the run. "3 works" needs both pairs to pass the same 4-of-5 rule in all three wordings; one of the six
passed. MiniLM does "as well" on text if its mean analogy score is at most 5 points lower; both have 100 %.

## What it means

- **We found no left/right that words and pictures clearly share.** In the planned test the `left - right` direction from text does not sort the
  pictures (50.2 % for two pictures of one object). Full sentences lean the right way in the follow-up, but unrelated text directions often do as well, so
  the lean is not evidence. It is not proof that nothing is shared either.
- **Choosing between the "left" and "right" caption fails, and not like a coin flip: the answer is mostly, for two wordings nearly always, "right".** At 768, "left star" is
  answered with "right" for 98.9 % of the pictures, "a star on the left" for 92.6 %, "star left" for 78.9 %. Half the pictures are on the right, so the score is about 50 %.
- **They do share "top" and "bottom".** For two pictures of one object, the text direction puts the top one further along in 90.9 % of pairs, and this
  holds against unrelated directions. Caption choice passes the 4-of-5 rule in only one of three wordings at 768, partly because of the same kind of bias:
  the "a star on the left" wording answers "bottom" for 96.2 % of the pictures and scores 51.7 %. With each object's own average removed it scores 84.1 %. That
  failure is a caption bias, not missing knowledge.
- **Do not read the four-way caption score alone.** It beats its shuffles in every wording (35.7 to 40.7 %, chance 25 %) while left vs right stays at 50 %.
- **The side is a tiny part of the picture vector.** Left and right of one object have cosine 0.993, two pictures of the same card 0.995. A student
  trained to match the vector could therefore ignore the side and lose almost nothing (our reading, not tested). Its score must be measured on the side itself.
- **The probe reads position, not a meaning of "left".** Looked at afterwards: a left/right probe used on top and bottom pictures of unseen objects follows
  their small sideways shift (correlation 0.33 to 0.43 in five seeds). A head trained with side labels gets the name from the labels, not from the teacher, and
  for the side alone the teacher adds nothing over raw pixels. That the student needs a head is the advice of the idea's table, not something tested here.
- **32 is not too small.** The enlarged 32 pictures pass the same probe rule.
- **Text: MiniLM does as well by the rule set before the run, but the test could not have told them apart.** Both score 100 % on the
  analogies, and mostly so does the lazy search. This is no reason to prefer either.

## The numbers

How to read them: percent, mean ± standard deviation over five card seeds. "Shuffled labels" is the mean ± standard deviation of 40 runs, averaged over
the seeds. "Over objects" is the 95 % interval over the 20 objects, averaged over the seeds. It decides nothing and is known to be too narrow for the probe.
A seed changes the exact positions, the folds and the shuffles. **The 20 objects are the same in every seed, so five seeds are not five independent tests.**

### Probe on objects it never saw (measure 4)

| Pictures | Score | Chance | Shuffled labels | Above all 40 shuffles | Over objects |
|---|---|---|---|---|---|
| EmbeddingGemma 2, 768: left vs right | 80.4 ± 3.3 | 50 | 50.3 ± 4.8 | 5 of 5 | 70 to 91 |
| EmbeddingGemma 2, 768: top vs bottom | 85.4 ± 7.3 | 50 | 50.3 ± 6.2 | 5 of 5 | 76 to 95 |
| EmbeddingGemma 2, 768: four sides | 74.4 ± 3.3 | 25 | 25.0 ± 2.9 | 5 of 5 | 64 to 85 |
| EmbeddingGemma 2, 32 enlarged: left vs right | 84.9 ± 3.3 | 50 | 50.2 ± 4.4 | 5 of 5 | 76 to 94 |
| EmbeddingGemma 2, 32 enlarged: top vs bottom | 90.6 ± 3.4 | 50 | 50.4 ± 6.6 | 5 of 5 | 83 to 98 |
| EmbeddingGemma 2, 32 enlarged: four sides | 85.8 ± 4.6 | 25 | 24.9 ± 2.7 | 5 of 5 | 77 to 95 |
| raw pixels, 32: left vs right | 100.0 ± 0.0 | 50 | 49.6 ± 13.9 | 5 of 5 | 100 to 100 |
| raw pixels, 32: top vs bottom | 100.0 ± 0.0 | 50 | 50.5 ± 13.3 | 5 of 5 | 100 to 100 |
| raw pixels, 32: four sides | 100.0 ± 0.0 | 25 | 25.0 ± 5.9 | 5 of 5 | 100 to 100 |
| raw pixels, 256: left vs right | 100.0 ± 0.0 | 50 | 50.0 ± 14.1 | 5 of 5 | 100 to 100 |
| raw pixels, 256: top vs bottom | 100.0 ± 0.0 | 50 | 50.7 ± 13.8 | 5 of 5 | 100 to 100 |
| raw pixels, 256: four sides | 100.0 ± 0.0 | 25 | 25.0 ± 6.3 | 5 of 5 | 100 to 100 |

### Picture to caption (measure 3)

| Picture to caption | Score | Chance | Shuffled labels | Above all 40 shuffles | Over objects |
|---|---|---|---|---|---|
| 768, "star left": left vs right | 49.6 ± 1.9 | 50 | 50.0 ± 1.9 | 0 of 5 | 45 to 54 |
| 768, "star left": top vs bottom | 64.8 ± 0.9 | 50 | 49.2 ± 5.2 | 5 of 5 | 56 to 74 |
| 768, "star left": four sides | 35.7 ± 1.6 | 25 | 24.8 ± 2.4 | 5 of 5 | 29 to 43 |
| 768, "a star on the left": left vs right | 50.1 ± 1.2 | 50 | 50.1 ± 0.8 | 0 of 5 | 48 to 52 |
| 768, "a star on the left": top vs bottom | 51.7 ± 0.7 | 50 | 50.1 ± 1.3 | 0 of 5 | 49 to 54 |
| 768, "a star on the left": four sides | 36.9 ± 0.7 | 25 | 25.0 ± 2.8 | 5 of 5 | 31 to 43 |
| 768, "left star": left vs right | 50.9 ± 0.7 | 50 | 50.0 ± 0.7 | 0 of 5 | 49 to 52 |
| 768, "left star": top vs bottom | 65.6 ± 1.4 | 50 | 49.4 ± 5.9 | 3 of 5 | 55 to 76 |
| 768, "left star": four sides | 40.7 ± 0.9 | 25 | 24.9 ± 2.8 | 5 of 5 | 33 to 49 |
| 32, "star left": left vs right | 50.9 ± 0.7 | 50 | 49.9 ± 2.1 | 0 of 5 | 46 to 56 |
| 32, "star left": top vs bottom | 66.0 ± 3.0 | 50 | 49.2 ± 5.8 | 3 of 5 | 56 to 76 |
| 32, "star left": four sides | 38.9 ± 1.5 | 25 | 25.0 ± 2.8 | 5 of 5 | 31 to 46 |
| 32, "a star on the left": left vs right | 52.1 ± 1.4 | 50 | 49.9 ± 2.0 | 0 of 5 | 48 to 57 |
| 32, "a star on the left": top vs bottom | 50.1 ± 0.3 | 50 | 50.0 ± 0.1 | 0 of 5 | 50 to 50 |
| 32, "a star on the left": four sides | 32.1 ± 0.5 | 25 | 25.1 ± 2.3 | 5 of 5 | 27 to 37 |
| 32, "left star": left vs right | 50.2 ± 1.2 | 50 | 50.0 ± 1.9 | 0 of 5 | 46 to 54 |
| 32, "left star": top vs bottom | 63.3 ± 0.8 | 50 | 49.5 ± 4.9 | 5 of 5 | 55 to 72 |
| 32, "left star": four sides | 39.9 ± 1.1 | 25 | 25.0 ± 2.9 | 5 of 5 | 33 to 47 |

### Text direction used on pictures (measure 5)

The direction is averaged over the three wordings and over the other 19 objects; each wording alone is in the follow-up below. "Same object" compares two pictures of one object and needs no halfway point.

| Text direction on pictures | Score | Chance | Shuffled labels | Above all 40 shuffles | Over objects |
|---|---|---|---|---|---|
| 768: left vs right | 45.2 ± 1.1 | 50 | 50.3 ± 2.4 | 0 of 5 | 40 to 50 |
| 768: left vs right, same object | 50.2 ± 1.0 | 50 | 51.2 ± 6.6 | 0 of 5 | - |
| 768: top vs bottom | 62.4 ± 1.2 | 50 | 49.2 ± 4.8 | 4 of 5 | 53 to 71 |
| 768: top vs bottom, same object | 90.9 ± 1.8 | 50 | 49.4 ± 10.2 | 5 of 5 | - |
| 32: left vs right | 49.6 ± 0.9 | 50 | 49.8 ± 1.9 | 0 of 5 | 45 to 54 |
| 32: left vs right, same object | 53.6 ± 4.9 | 50 | 49.6 ± 6.0 | 0 of 5 | - |
| 32: top vs bottom | 66.4 ± 1.4 | 50 | 49.5 ± 5.4 | 5 of 5 | 57 to 75 |
| 32: top vs bottom, same object | 94.4 ± 2.7 | 50 | 48.9 ± 10.7 | 5 of 5 | - |

### Follow-up, written after the results were known (decides nothing)

A review asked two things: what does the caption choice answer, and does the text direction work for one wording at a time? 768 pictures, planned captions, five seeds pooled:

| Captions | Answers "right" or "bottom" | Caption choice | Choice, object average removed | Text direction, same object | Swaps as high | Unrelated directions as high |
|---|---|---|---|---|---|---|
| "star left": left vs right | 78.9 | 49.6 | 50.5 | 46.2 | 74.4 | 58.7 |
| "a star on the left": left vs right | 92.6 | 50.1 | 58.6 | 59.6 | 6.8 | 27.1 |
| "left star": left vs right | 98.9 | 50.9 | 51.9 | 48.4 | 59.9 | 54.2 |
| "star left": top vs bottom | 56.7 | 64.8 | 86.6 | 90.1 | 0.0 | 0.0 |
| "a star on the left": top vs bottom | 96.2 | 51.7 | 84.1 | 86.7 | 0.0 | 0.0 |
| "left star": top vs bottom | 51.4 | 65.6 | 87.5 | 92.0 | 0.0 | 0.0 |

- **Object average removed:** subtracts the object's mean lead of one caption over the other. It needs pictures of both sides, so it explains a failure but is not a way to use the teacher.
- **Swaps as high:** share of all 2^20 ways to swap the two sides per object that score at least as high. It only asks whether the objects agree.
- **Unrelated directions as high:** share of 380 text directions from one object name to another that sort the same pairs at least as well.

**The swaps are not enough here.** A direction that has nothing to do with the side can overlap the pictures' left/right by accident, and then it does so for
all objects at once. Of 40 fake teachers with unrelated sides in words and pictures, 22 came under 5 % of swaps, but only 4 under 5 % of unrelated directions.

The same with 4 prefixes x 5 wordings. "Bare" is "star left" and "left star" (8 combinations), "sentence" is the other three wordings (12):

| Pictures, captions | Caption choice | Text direction, same object | Under 1 % of swaps | Under 5 % of unrelated directions |
|---|---|---|---|---|
| 768, left vs right, bare | 48.6 to 50.9 | 44.6 to 59.8 | 0 of 8 | 0 of 8 |
| 768, left vs right, sentence | 48.3 to 52.5 | 53.0 to 76.2 | 9 of 12 | 1 of 12 |
| 768, top vs bottom, bare | 57.2 to 65.6 | 83.3 to 92.0 | 8 of 8 | 8 of 8 |
| 768, top vs bottom, sentence | 48.9 to 63.8 | 82.1 to 90.5 | 12 of 12 | 11 of 12 |
| 32, left vs right, bare | 47.4 to 51.4 | 43.8 to 55.4 | 0 of 8 | 0 of 8 |
| 32, left vs right, sentence | 49.4 to 52.5 | 52.6 to 65.3 | 7 of 12 | 0 of 12 |
| 32, top vs bottom, bare | 55.7 to 66.0 | 83.3 to 95.9 | 8 of 8 | 8 of 8 |
| 32, top vs bottom, sentence | 48.7 to 70.5 | 84.6 to 95.6 | 12 of 12 | 12 of 12 |

- Every sentence combination lies above 50 % on left vs right, in both sizes. The combinations are much alike, so this is not twelve independent hits.
- The best one is 76.2 % ("a white star on the left side of a black picture", document prefix, 768); 2.6 % of unrelated directions do as well, and it is the best of 20.
- At 768 the `top - bottom` direction sorts left and right pictures better than `left - right` does in 19 of 20 combinations (82.6 against 76.2 % for the
  best one). So the lean there is not special to the words "left" and "right". At 32 this happens in 2 of 20.

### Cosines (measures 1 and 2)

In brackets: the same with shuffled labels. A cosine has no chance level. "Same recipe" cannot change under this shuffle.
The text columns pool the three wordings; each wording alone is in the JSON.

Raw:

| Pair | Gemma, 768 | Gemma, 32 enlarged | raw pixels, 32 | raw pixels, 256 | Gemma, text | MiniLM, text |
|---|---|---|---|---|---|---|
| same object, left and right | 0.993 ± 0.000 (0.991 ± 0.001) | 0.992 ± 0.000 (0.988 ± 0.001) | 0.000 ± 0.000 (0.008 ± 0.003) | 0.000 ± 0.000 (0.007 ± 0.002) | 0.953 ± 0.000 (0.923 ± 0.003) | 0.825 ± 0.000 (0.734 ± 0.014) |
| same object, top and bottom | 0.990 ± 0.001 (0.991 ± 0.001) | 0.985 ± 0.001 (0.988 ± 0.001) | 0.000 ± 0.000 (0.008 ± 0.003) | 0.000 ± 0.000 (0.007 ± 0.002) | 0.926 ± 0.000 (0.923 ± 0.003) | 0.816 ± 0.000 (0.733 ± 0.014) |
| both of these together | 0.992 ± 0.000 (0.991 ± 0.000) | 0.989 ± 0.000 (0.988 ± 0.000) | 0.000 ± 0.000 (0.008 ± 0.003) | 0.000 ± 0.000 (0.007 ± 0.002) | 0.939 ± 0.000 (0.923 ± 0.003) | 0.820 ± 0.000 (0.734 ± 0.014) |
| same object, a quarter turn away | 0.991 ± 0.000 (0.991 ± 0.000) | 0.988 ± 0.000 (0.988 ± 0.000) | 0.013 ± 0.001 (0.008 ± 0.001) | 0.010 ± 0.001 (0.007 ± 0.001) | 0.915 ± 0.000 (0.923 ± 0.001) | 0.691 ± 0.000 (0.734 ± 0.007) |
| other object, same side | 0.896 ± 0.000 (0.895 ± 0.000) | 0.911 ± 0.000 (0.909 ± 0.000) | 0.632 ± 0.002 (0.169 ± 0.011) | 0.565 ± 0.002 (0.151 ± 0.010) | 0.890 ± 0.000 (0.846 ± 0.001) | 0.425 ± 0.000 (0.302 ± 0.004) |
| same recipe, other picture or wording | 0.995 ± 0.001 (0.995 ± 0.000) | 0.993 ± 0.000 (0.993 ± 0.000) | 0.825 ± 0.004 (0.825 ± 0.000) | 0.750 ± 0.003 (0.750 ± 0.000) | 0.977 ± 0.000 (0.977 ± 0.000) | 0.874 ± 0.000 (0.874 ± 0.000) |

After subtracting the mean, fitted on 16 objects and used on the other 4:

| Pair | Gemma, 768 | Gemma, 32 enlarged | raw pixels, 32 | raw pixels, 256 | Gemma, text | MiniLM, text |
|---|---|---|---|---|---|---|
| same object, left and right | 0.948 ± 0.002 (0.930 ± 0.004) | 0.911 ± 0.005 (0.880 ± 0.006) | -0.193 ± 0.005 (-0.182 ± 0.004) | -0.168 ± 0.004 (-0.160 ± 0.003) | 0.701 ± 0.001 (0.520 ± 0.020) | 0.772 ± 0.001 (0.635 ± 0.020) |
| same object, top and bottom | 0.920 ± 0.004 (0.930 ± 0.004) | 0.851 ± 0.005 (0.880 ± 0.006) | -0.191 ± 0.002 (-0.182 ± 0.004) | -0.167 ± 0.002 (-0.160 ± 0.003) | 0.546 ± 0.001 (0.519 ± 0.019) | 0.735 ± 0.001 (0.634 ± 0.020) |
| both of these together | 0.934 ± 0.003 (0.930 ± 0.001) | 0.881 ± 0.004 (0.880 ± 0.002) | -0.192 ± 0.003 (-0.182 ± 0.003) | -0.168 ± 0.002 (-0.160 ± 0.002) | 0.623 ± 0.001 (0.520 ± 0.016) | 0.754 ± 0.001 (0.634 ± 0.019) |
| same object, a quarter turn away | 0.928 ± 0.003 (0.930 ± 0.001) | 0.879 ± 0.002 (0.880 ± 0.001) | -0.177 ± 0.002 (-0.182 ± 0.002) | -0.156 ± 0.002 (-0.160 ± 0.001) | 0.468 ± 0.001 (0.520 ± 0.008) | 0.575 ± 0.001 (0.635 ± 0.010) |
| other object, same side | 0.063 ± 0.013 (0.051 ± 0.001) | 0.057 ± 0.030 (0.039 ± 0.001) | 0.552 ± 0.009 (-0.002 ± 0.032) | 0.484 ± 0.008 (-0.001 ± 0.028) | 0.310 ± 0.008 (0.034 ± 0.017) | 0.211 ± 0.007 (0.039 ± 0.013) |
| same recipe, other picture or wording | 0.963 ± 0.004 (0.963 ± 0.000) | 0.930 ± 0.001 (0.930 ± 0.000) | 0.793 ± 0.005 (0.793 ± 0.000) | 0.710 ± 0.003 (0.710 ± 0.000) | 0.860 ± 0.000 (0.860 ± 0.000) | 0.829 ± 0.000 (0.829 ± 0.000) |

### Text only

The probe is almost free here, because the word is in the caption. All three wordings are in its training part; only the objects are new.

| Text | Score | Chance | Shuffled labels | Above all 40 shuffles | Over objects |
|---|---|---|---|---|---|
| EmbeddingGemma 2: left vs right | 100.0 ± 0.0 | 50 | 49.8 ± 11.6 | 5 of 5 | 100 to 100 |
| EmbeddingGemma 2: top vs bottom | 100.0 ± 0.0 | 50 | 50.7 ± 11.5 | 5 of 5 | 100 to 100 |
| EmbeddingGemma 2: four sides | 100.0 ± 0.0 | 25 | 25.2 ± 4.9 | 5 of 5 | 100 to 100 |
| MiniLM: left vs right | 99.3 ± 0.7 | 50 | 50.2 ± 10.8 | 5 of 5 | 98 to 101 |
| MiniLM: top vs bottom | 100.0 ± 0.0 | 50 | 50.2 ± 12.2 | 5 of 5 | 100 to 100 |
| MiniLM: four sides | 99.8 ± 0.2 | 25 | 25.0 ± 4.7 | 5 of 5 | 99 to 100 |

Analogy (measure 6): `ball left - ball right + star right`. Random choice would score 1.3 %, but the lazy search with `star right` alone is the bar.
The captions are the same for every seed, so there is no spread over seeds. Where the lazy search has 100 %, the analogy shows nothing.

| Analogy | Score | Lazy search | Shuffled labels |
|---|---|---|---|
| EmbeddingGemma 2, "star left": left vs right | 100.0 | 100.0 | 25.6 ± 3.0 |
| EmbeddingGemma 2, "star left": top vs bottom | 100.0 | 85.3 | 25.8 ± 3.2 |
| EmbeddingGemma 2, "a star on the left": left vs right | 100.0 | 100.0 | 29.2 ± 4.7 |
| EmbeddingGemma 2, "a star on the left": top vs bottom | 100.0 | 100.0 | 29.3 ± 4.5 |
| EmbeddingGemma 2, "left star": left vs right | 100.0 | 100.0 | 26.1 ± 3.0 |
| EmbeddingGemma 2, "left star": top vs bottom | 100.0 | 60.8 | 26.3 ± 3.1 |
| MiniLM, "star left": left vs right | 100.0 | 100.0 | 30.7 ± 4.2 |
| MiniLM, "star left": top vs bottom | 100.0 | 100.0 | 30.8 ± 4.2 |
| MiniLM, "a star on the left": left vs right | 100.0 | 100.0 | 33.1 ± 5.7 |
| MiniLM, "a star on the left": top vs bottom | 100.0 | 100.0 | 33.3 ± 5.7 |
| MiniLM, "left star": left vs right | 100.0 | 100.0 | 31.2 ± 4.9 |
| MiniLM, "left star": top vs bottom | 100.0 | 100.0 | 31.5 ± 4.9 |

### The average vector (measure 7): the score to beat later

It answers with the mean of 16 objects for the other 4. It uses no side labels, so it has no chance level and no shuffled twin.
The spread is between the five folds, averaged over the seeds. Compare squared errors only within one row: the spaces differ.

| Vectors | Cosine | Spread between folds | Mean squared error | Spread between folds |
|---|---|---|---|---|
| EmbeddingGemma 2, 768 | 0.943 | 0.005 | 1.44e-04 | 1.3e-05 |
| EmbeddingGemma 2, 32 enlarged | 0.951 | 0.006 | 1.24e-04 | 1.5e-05 |
| raw pixels, 32 | 0.407 | 0.016 | 4.46e-02 | 4.5e-03 |
| raw pixels, 256 | 0.384 | 0.018 | 5.12e-02 | 4.4e-03 |
| EmbeddingGemma 2, text | 0.917 | 0.002 | 2.08e-04 | 5.6e-06 |
| MiniLM, text | 0.524 | 0.017 | 1.90e-03 | 5.1e-05 |

## The 15 questions

1. **Is the new part running?** Yes: 320 different vectors for 320 pictures in every seed and size, 240 for 240 captions, and the picture vectors carry the side.
2. **Is the cause proven?** No. Caption matching fails on left and right with nearly the same answer every time; where that bias comes from is not known.
3. **Does the test measure the model that will be used?** The vectors, yes: same teacher, same inputs. The trained head does not exist yet.
4. **Five seeds, how many variants?** Five seeds, one version, nothing tuned. The planned measures and rules did not change after the first real vector; the follow-up (20 caption variants) was added later and decides nothing. Same 20 objects throughout.
5. **Can the test fail and pass?** Yes: a fake teacher with the side passes the kill rule; "axis only" (four-way score 49 %) and "object only" fail it.
6. **What does a lazy answer score?** Shuffled labels fall to 25 and 50 %; average vector and lazy search are above; always answering "right" gives 50 %, and the caption choice nearly does that.
7. **Did the thing we care about move?** The side was measured directly. Whether a student learns it was not.
8. **Suspiciously round numbers?** 100 % for raw pixels is expected. 100 % on text and analogies means those tests are too easy.
9. **Is the signal correct and learnable?** Eight cards were looked at in both sizes and the sides are right; raw pixels give 100 %.
10. **Could the answer be in the input?** In the captions yes, the word is there. In pictures only as position, which is the question itself.
11. **Does the guard look at the real path?** The kill rule ran on the saved 768 vectors. The size passes through without resizing. No official picture vector without a caption exists here to compare with.
12. **How much different data?** 20 objects, 80 recipes, 1600 scenes, 240 captions. The independent units are the 20 objects.
13. **Is the old number still valid?** The published probe range for other encoders (77 to 99 %) is only a hint; no old number of ours was used.
14. **What if something is missing?** The script stops when a vector file or a seed is missing.
15. **Did the run finish?** Yes, all five seeds. A second run from the cache gave the same JSON, byte for byte.

## Limits

- White shapes on black, one object per picture, 20 objects in all. Nothing here says how the teacher does on photographs.
- The size of the score depends on white on black. Colours swapped, seed 0 only, by a reviewer afterwards: left vs right 67.5 % (highest shuffle 57.5 %)
  instead of 84.4 %, top vs bottom 85.6 % (72.5 %) instead of 76.2 %.
- The picture path does carry meaning: a reviewer matched pictures to the 20 object names and got 95 to 97 % at 768 (chance 5 %). So the weak left/right is not
  simply a broken picture path. These reviewer checks are not in the script.
- The 32 pictures score higher than the 768 ones on the four-way probe in all five seeds. Looked at afterwards, not a planned comparison, and the two sizes
  are also drawn slightly differently at the edges. Do not build on it.
- "star left" and "left star" hold the same words, so there are really two wordings, not three.
- Weakest seed for the kill rule: top vs bottom in seed 0, 76.2 % against a highest shuffle of 71.9 %.

- The follow-up was chosen after seeing the results. Its unrelated directions come from object names only; another choice could give another share.

## Run it again

`embed --seed 0..4` on the GPU with the flags of `notes/teacher-gpu.md` (one seed per call), then `measure --seed 0..4` and `combine` on the CPU.
The follow-up needs `embed-prompts` once on the GPU before `combine`; it writes `text_prompts.npz`.
The vectors with their object, side and wording ids stay in `.data/left_or_right/` (not tracked): `text.npz` and `pictures_seed0.npz` to `pictures_seed4.npz`.
