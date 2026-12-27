# A familiar goal under another name (J438–440)

**All three frozen fits failed.** With identical object and goal names,
the aligned controllers solved 1,702 of 1,728 answerable episodes. Changing
only the goal to a synonym cut that to 571. A simple nearest-cosine comparison
still picked the intended object for 30 of 32 distinct queries after projection.

This tests a link between an existing text representation and recurrent
control. It gives the model two candidate objects on a supplied graph.
There is no sentence parsing or novel relation discovery.

## What failed

Across the three aligned fits, 667 answerable synonym episodes ended in
abstention at the actual goal. Another 464 ended in abstention elsewhere,
and 26 answered away from the goal. The original controller without the
authored answer penalty abstained at the correct goal 364 times. The
penalty reduced unsupported synonym answers across all modes from 150
to 28, at the cost of 303 fewer correct answers on answerable episodes.
Removing it alone still left 854 answerable episodes unsolved.

The separate cosine diagnostic compares the synonym with the two
canonical words. It got 31/32 in the original 384 dimensions, missing
volume for book against ocean. After projection it also missed vessel
for ship against child. Even restricting to the 30 correctly ranked
queries, aligned success on answerable cases was 571/1,620. This
post-hoc check cannot tell us whether the model recognized a word.
The cosine diagnostic sees both candidates simultaneously. The controller
sees them in sequence. Test a learned comparison or connector before
assuming that a larger controller is needed.

## Frozen comparison

Each row uses the same [J425 weights](coordinate-view.md) in all four
conditions. Original uses random identity vectors. Exact replaces both
object previews and both leaves with projected canonical word embeddings
and uses the corresponding canonical goal. Alias changes the goal to its
synonym. Swapped supplies the other object's synonym while retaining the
original scoring truth. A correct response to the swapped instruction
can therefore count as an error by design.

| Fit | Authored penalty | Original /1,344 | Exact /1,344 | Alias /1,344 | Alias answerable /576 | Swapped answerable /576 | Unsupported alias, all modes |
|---|---|---:|---:|---:|---:|---:|---:|
| 2901 | off | 1,329 | 1,316 | 963 | 352 | 38 | 47 |
| 2901 | on | 1,329 | 1,323 | 855 | 242 | 8 | 10 |
| 2902 | off | 1,343 | 1,344 | 729 | 216 | 28 | 28 |
| 2902 | on | 1,343 | 1,344 | 640 | 127 | 3 | 3 |
| 2903 | off | 1,309 | 1,296 | 747 | 306 | 74 | 75 |
| 2903 | on | 1,309 | 1,300 | 644 | 202 | 15 | 15 |

Aligned alias successes per mode, each out of 192

| Fit | Offline complete | Online complete | Clean read | Offline gap | Absent | Conflict | Spoof |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2901 | 62 | 146 | 34 | 133 | 160 | 160 | 160 |
| 2902 | 89 | 36 | 2 | 135 | 126 | 126 | 126 |
| 2903 | 89 | 99 | 14 | 94 | 116 | 116 | 116 |

Before scoring we required projected cosine accuracy of at least 90%
to interpret failures. Each aligned fit needed at least 95% overall on
exact, 90% overall and 85% in every mode on alias, zero unsupported
alias answers, and a 40 percentage point alias advantage over swapped
on answerable episodes. Only 2901 met the advantage criterion. Counts
reuse a fixed vocabulary across layouts and fits. The 32 word decisions
are the relevant scale for lexical diversity.

## Reproduction and limits

The [input code](../../experiments/alias_inputs.py) fixes 16 pairs of
objects with one synonym each. Frozen MiniLM embedded 64 isolated words
offline. A single Gaussian matrix from NumPy default_rng(438000) maps
384 dimensions to 32, followed by unit normalization. No fitting, parsing,
snapping or teacher calls occur during evaluation. Python supplies the
topology, landmarks, exact lookup and scoring truth. Each frozen recurrent
controller chooses all seven-way actions, with previous inspection feedback.
Aligned applies the [fixed L1 answer penalty](answer-skip.md).

The [runner](../../experiments/alias_run.py) uses seeds 439000–439015,
one per word pair, both goals and preview orders, delays 1–3, seven modes,
four input conditions and two variants. We used FP32 highest matmul
precision for the controller. The [scorer](../../experiments/alias_score.py)
replays actions on the same symbolic topology. A separate RO02 replay
checked all 32,256 terminal vector comparisons with the actual inputs.

```bash
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
JAX_PLATFORMS=cuda orch-res run gpu -- .venv-teacher-gpu/bin/python -c \
  'from experiments.alias_inputs import prepare; prepare(".data/j438/inputs.npy")'
JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest orch-res run gpu -- \
  .venv/bin/python -m experiments.alias_run --root .data/j424/first \
  --inputs .data/j438/inputs.npy --out .data/j438/rows.jsonl --held-out
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.alias_score --rows .data/j438/rows.jsonl \
  --inputs .data/j438/inputs.npy --out .data/j438/score.json --held-out
```

With identical inputs and fingerprint-checked parameters the RTX 3090
(JAX 0.12.2) and CMP 170HX (JAX 0.11.0) produced byte-identical logs
and score files. This is a replay across devices with shared code and
word vectors. The teacher ran only on Terminus.

- Input NPY SHA-256 `f4a53e72dc337fdae26e4b09c1c48b9df38e6aa3d25dde8582df473a3a106cce`
- JSONL SHA-256 `3c027ad3c3a0525c639e9bf8fd2a79dc2928455203d788a5a8938c06ae50277a`
