# Reusing the recurrent policy

Call `jepa_play.policy_step.validate_alignment(params)` before compiling
the aligned step. Pass the already encoded observation and recurrent
state to `policy_step.step(params, observation, state)`. Reset with
`params["h0"]` for each episode. The default retains the fixed
[answer comparison](results/answer-skip.md). For the underlying
seven-action policy pass `aligned=False`. Keep the flag static under JIT.

The caller supplies memory and executed-action feedback, applies the
chosen action in the environment and handles episode limits. The step
returns the next state, logits, action, margin and detached segment
latent. It adds no trained weights. Historical entry points are unchanged.

## Compatibility check

Required bitwise agreement on CPU with the archived aligned step for
all six [revised fits](results/unified-demonstrations.md). Used the first
and last row of each training task through its final active step, including
any earlier observations excluded from the loss. All five outputs matched
on all 56 steps per fit. This checks recurrent replay on supplied inputs.
It gives no evidence about unfamiliar tasks or other backends.

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nice -n 19 taskset -c 10,11 .venv/bin/python - <<'PY'
import numpy as np
from experiments import unified_batch,policy_parity
from jepa_play import policy_step
b=unified_batch.training_batch()
tasks=b['keys'][:,0]
rows=[i for t in np.unique(tasks) for i in np.flatnonzero(tasks==t)[[0,-1]]]
episodes=[b['obs'][i,:np.flatnonzero(b['valid'][i])[-1]+1] for i in rows]
for root in ['.data/j492','.data/j492/repeat']:
 for seed in range(2901,2904):
  with np.load(f'{root}/unified/combination_mixed_s{seed}.npz',allow_pickle=False) as archive:
   p=dict(archive)
  policy_step.validate_alignment(p)
  print(root, seed, policy_parity.compare(p,episodes,candidate=policy_step.step))
PY
```
