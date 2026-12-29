# Round 172 · Choosing exchanges and when to stop

A 98-parameter supervised head and a frozen [4,337-parameter predictive operator](role-stability.md) solved all 512 five-slot rearrangements with a shortest plan in each fit. Training the head used only three slots. **The full gate failed.** Two fits timed out at eight slots. Every fit failed at sixteen.

| Slots | Shortest with STOP / 512, fits 11, 12, 13 | Timeouts | Stopped in wrong order |
|---|---|---|---|
| 3 | 512, 512, 512 | 0, 0, 0 | 0, 0, 0 |
| 5 | 512, 512, 512 | 0, 0, 0 | 0, 0, 0 |
| 8 | 510, 511, 511 | 1, 1, 0 | 0, 0, 0 |
| 16 | 488, 483, 493 | 5, 4, 1 | 0, 0, 0 |

## What runs inside the model

The model encodes the start and goal once. At each step a shared 4 → 16 → 1 network scores pairs. A learned scalar STOP competes with the pair scores. The chosen pair drives the same latent update at every step. No candidate simulation, correct move, distance, teacher, external store or intermediate environment observation enters the decision. Scoring executes the completed tape independently. With 4,435 active FP32 values the parameters occupy 17,740 bytes. This excludes the training target, executable and working state.

The harness supplies the whole desired permutation of distinct objects, slots, legal pair mask, cosine features for both diagonal and both crossed comparisons, argmax, hard sender gather, STOP absorption and a budget of N commands including STOP. A scan runs all N ticks even for early stops. Pair scoring costs quadratic work per tick. The experiment retains all post-action states for inspection. This is a structured permutation task. An authored rule can place a misplaced object at each step and achieve a shortest plan.

## Controls and thresholds

At every size and seed we required at least 99% shortest solutions and zero timeouts or incorrect stops. At sizes above three we also required a 25 percentage point advantage on distance ≥2 over the untrained head, frozen state and constant STOP. All such margins passed. The tightest was 70 extra successes in 225 multi-step trials at size five. The untrained control uses the same cosine features. Independent review replayed all 36,864 command tapes and checked optimality by counting permutation cycles and by exhaustive search at sizes three and five. Both eight-slot timeouts ended in the right order without STOP. They remain failures.

Replacing hard routing with scripted swaps left every command unchanged. This tests decisions only. Tapes alone cannot establish intermediate latent fidelity. Soft routing produced different tapes even when the totals tied. At size sixteen it added one shortest success in fits 11 and 13, still below the gate.

## Run it

Use [round 170 JEPA fits](role-operator.md) in FITS. With a fresh HEADS directory under a GPU lease run `python -m experiments.exchange_fit FITS/jepa-11.npz HEADS --seed 11` and repeat for 12 and 13. Evaluate via `python -m experiments.exchange_eval FITS HEADS OUT` with `--dev` first in a separate directory. The training mask marks all swaps that strictly increase correctly occupied slots, or STOP on an already solved example. Adam 0.003, 1,500 steps, batch 64, 512 states from seed 880000, normalized Gaussian objects, JAX FP32 highest. The three seeds vary initialization and sampling and use the corresponding frozen operator. Held seed 880500 + N, same 512 worlds across fits, quarter solved, quarter single swap, remainder uniform permutations. All six three-slot goal permutations repeat.

Run the CPU demo with literal labels. Each label seeds a random vector. The model receives no word meanings. After the single planning call the demo streams one text segment per command and asynchronously renders the corresponding post-action latent tile. The resulting page replays the run offline.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m demos.exchange_plan \
  FITS/jepa-11.npz HEADS/head-11.npz exchange.html \
  --start Amber Coral Jade Onyx Pearl Ruby Sky Violet \
  --goal Jade Pearl Sky Coral Ruby Amber Violet Onyx
```

The example produced seven swaps and STOP. All eight segments had ordered images and independent playback reached the requested arrangement. These experimental weights are separate from the public reference.
