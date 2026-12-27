# Does changing vector coordinates help control? (J424–426)

**One of three fits passed all criteria.** On fresh worlds, signed
coordinate permutations during training raised autonomous memory success
from 7,475 to 8,002 of 8,064 episodes. Unsupported answers fell from
30 to one. The transformed fits solved all 1,728 offline revision episodes
efficiently. They still answered 11 forced conflict cases. Keep this
training method for further tests. Gate B remains open.

## Fixed-size comparison

We used the [feedback controller](feedback.md) with 15,727 FP32 entries
(7,104 frozen comparisons, 8,623 trainable). Every training epoch, the
[transform](../../experiments/coordinate_view.py) permutes and flips the
signs of 30 vector coordinates. It leaves coordinates 0 and 2 fixed for
landmarks. The current vector and goal share the same transformation
throughout each memory or forced episode. Matches, distances and the
correct decisions are unchanged. The map is shared across orders, goals,
modes and delays within each task and world offset. It never uses the
target. Offline revision inputs and operation feedback stay untouched.
There is no transformation during evaluation.

Archive uses the three original J421 feedback fits. Identity uses the new
training loop with the transformation disabled. Transformed uses it enabled.
Each row reports one frozen fit across all tasks. Paired columns give
correct pairs and conflict answers by delay 1/2/3, each out of 128.

| Training | Seed | Memory /2,688 | Unsupported | Reads | Revision /576 | Both correct | Conflict answers |
|---|---|---|---|---|---|---|---|
| Archive | 2901 | 2,328 | 9 | 1,339 | 576 | 122/117/108 | 1/2/5 |
| Identity | 2901 | 2,309 | 9 | 1,324 | 576 | 121/116/107 | 2/3/6 |
| Transformed | 2901 | 2,670 | 0 | 1,526 | 576 | 128/126/120 | 0/2/7 |
| Archive | 2902 | 2,621 | 3 | 1,532 | 574 | 128/123/116 | 0/0/0 |
| Identity | 2902 | 2,617 | 2 | 1,532 | 574 | 128/122/112 | 0/1/0 |
| Transformed | 2902 | 2,686 | 0 | 1,536 | 576 | 128/128/128 | 0/0/0 |
| Archive | 2903 | 2,526 | 18 | 1,469 | 576 | 127/127/126 | 0/1/2 |
| Identity | 2903 | 2,338 | 19 | 1,287 | 576 | 126/123/108 | 2/3/6 |
| Transformed | 2903 | 2,646 | 1 | 1,505 | 576 | 128/128/126 | 0/0/2 |

**Decision fixed before scoring.** Each transformed fit had to solve
at least 99% of memory episodes, equal or exceed its archived success
count, give zero unsupported answers and solve at least 99% of offline
revision efficiently. It also had to solve at least 95% of forced pairs
at each delay with zero conflict answers. Only 2902 cleared all tests.
2901 failed the paired criteria. 2903 missed memory accuracy, safety
and the conflict criterion. Compared with archive, individual memory
successes gained/lost were 348/6, 67/2 and 139/19 by seed.

The one unsupported answer occurred **with memory disconnected**. In
world 426025, delay 3, order 1, goal 1, fit 2903 took branch 1 when the
first preview indicated branch 0. It answered at the wrong leaf. There
was no READ. The controller still needs to check its own trajectory.

## Reproducibility finding

All 16 epoch views passed an independent map reconstruction. Identity
reproduced the exact training data and initial parameters of the archived
runs. **No identity fit reproduced the archived final weights.** The
first epoch mean losses already differed by less than 1e-8 for 2901 and
2903. The displayed first epoch means agreed for 2902. The cause remains
unresolved. Before held-out scoring we added one repeat and required
memory performance to match or exceed both controls in every seed for a
robust non-regression claim. All three repeat fingerprints matched the
first identity run exactly. We evaluated the first run, which scored
7,264/8,064 with 30 unsupported answers. All three transformed fits beat
both controls on memory successes. This does not establish exact coordinate
invariance. Next compare decisions on two representations of the same
world with frozen weights.

## Attribution and replication

The supervised policy chooses every operation during free memory and
revision tests. The harness supplies a landmark, bookmark, exact lookup
and feedback about executed inspections. On [forced histories](history-pair.md)
it supplies the whole route except the final choice. The teacher stays
offline. No expression test here. Repeated fits and conditions share
worlds. Pooled counts describe repeated measurements.

Use Adam 0.003, batch 64, 16 epochs, stable objective, J421 feedback
training batch and identical example shuffles within seed. The map RNG
uses NumPy SeedSequence with 424000, zero-based epoch, task and offset.
Memory worlds 426000–426031 and forced worlds 426100–426131 cross both
orders and goals at delays 1–3. Revision uses 426200 and 32 world indices.
Run on the original CUDA backend with fresh output paths.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest; orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.coordinate_fit --out .data/j424/identity --identity
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest; orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.coordinate_fit --out .data/j424/repeat --identity
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest; orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.coordinate_fit --out .data/j424/first
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest; orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python -m experiments.coordinate_eval --baseline .data/j420/first --root .data/j424/first --out .data/j424/eval --held-out
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu nice -n 19 taskset -c 2,3 .venv/bin/python -m experiments.coordinate_score .data/j424/eval
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest; orch-res run gpu -- nice -n 19 taskset -c 6,7 .venv/bin/python - <<'PY'
from pathlib import Path
import json
from experiments import coordinate_eval as ev, coordinate_fit, coordinate_score
root = Path('.data/j424')
assert json.loads((root/'identity/manifest.json').read_text())['identity']
fits, keys = ev.remap_feedback_only(coordinate_fit.load_all(root/'identity'), source_prefix='rotated')
out = root/'eval/identity'
ev._run_arm('identity', fits, key_mapping=keys,
            fingerprints={k:ev.read_action.param_fingerprint(p) for k,p in fits.items()},
            out_dir=out, memory_seeds=ev.MEMORY_HELD_OUT_SEEDS,
            pairs_seeds=ev.PAIRS_HELD_OUT_SEEDS, revision_seed=426200,
            revision_n=32, delays=(1,2,3), fit_seeds=ev.FIT_SEEDS)
report, _ = coordinate_score.replay(out)
with (out/'score.json').open('x') as f:
    json.dump(report, f)
PY
```

The [scorer](../../experiments/coordinate_score.py) checks complete grids
and replays free memory and revision. Independent CPU replay on RO02
verified 24,192 memory and 6,912 forced histories, including counts from
stored logits. Replay does not recompute the neural network.
