# Round 166 · Inspect named records with one frozen controller

The [history controller](history-control.md) transferred to literal record names without a weight update. Each fit passed all 16 groups of 64 transcripts. Clearing the state after the two initial signs or using the round 161 weights gave zero complete groups. These counts require the correct sequence of inspected rows, verification calls, replies and terminal decisions. Zero complete groups does not mean every answer was wrong.

## Try it

With a private round 164 FITS directory, run `python -m demos.record_view FITS cases.html`. The offline page switches among four prerecorded runs of seed 11. The controller checks, proceeds or refuses. Each action comes with a colored tile computed from the recurrent state.

To supply your own example, use a fresh filename and non-sensitive labels.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m demos.record_check FITS check.html \
  --seed 11 --cue kitchen --history 1 -1 \
  --row kitchen 1 -1 --row roof -1 1 --row kitchen 1 none
```

Here the history disagrees. The controller requests corroboration of the first kitchen reading and refuses when the sources conflict. The HTML contains user-supplied names and observed values.

## What transfers

The model observes two signs, then the elementwise product of a query and a record name, plus the latest reading. Python maps UTF-8 strings to 31-dimensional random unit vectors deterministically using the first eight SHA-256 digest bytes as a little-endian seed. A row is retrieved only when requested. An external vector store uses one-hot row addresses. Python supplies the cursor, call limits, sign convention, text and pixels. Neither a tokenizer nor a teacher is involved.

Run `python -m experiments.record_transfer FITS ROUND161_FITS OUT` on CPU for seeds 11–13. Each fixed pair alternates A B A B. Queries switch between A and B on identical readings. Which name has agreeing readings, global sign, history polarity and four verification conditions are crossed. The script compares names and signs after the rollout and provides a perfect baseline. Each fit needed 15/16 perfect groups, five more than each control and zero terminal decisions on inexact transcripts. All three achieved 1,024/1,024 exact transcripts.

The limited protocol assumes exactly two relevant readings and trusts the second. Names require exact spelling. The benchmark includes neither natural-language parsing nor unmarked corruption. A wrong trusted reading can still cause a confident wrong answer.
