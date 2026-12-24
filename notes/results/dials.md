# Two dials and an optional fact

The [interactive demo](../../demos/dials.html) runs locally in a modern browser.
Generate the local weights with the first reproduction command below. Try Tick then
Swap. Reset and reverse the moves. The model never saw a matching pair in
training, yet it can predict both sequences from (2, 2).

## What the experiment isolates

The [earlier core](tiny-core.md) predicted an answer after repeated computation.
It received no explicit target for what should change on each step. Here each
step predicts the state after a specified action. Tick advances the first dial
modulo five. Swap exchanges the dials. The only goal is to predict the exact
ordered pair after all requested actions.

Training excludes every transition that starts **or ends** on matching dials.
That leaves 15 Tick and 20 Swap examples. We test every length-eight sequence
from each of the five excluded states. Training and evaluation share individual
actions and some intermediate states. These are exhaustive counts in a tiny
deterministic world, not independent samples of real-world reasoning.

## When the state structure is supplied

[Experiment](../../experiments/dials.py) · [Counts and configuration](dials.json)

Each dial gets five indicator channels. Fit a separate linear map per action by
ridge regression. Feed each predicted vector directly into the next map, with
no intermediate rounding, simulator feedback or labels. Only the final state
is decoded for scoring.

| Variant | Exact pairs out of 1,280 |
| --- | ---: |
| Ordered actions | 1,280 |
| Same actions reversed | 710 |
| Return the starting pair | 65 |
| One indicator per joint state | 0 |

This passes the predefined 95% threshold and 20-point margins. The joint code
has a zero row for every unseen state by construction. Its failure is expected.
The result shows that the chosen representation makes this task easy.

For the memory test, use all 25 starting pairs so the first dial alone cannot
reveal the hidden second dial. With both visible the same maps solve 6,400/6,400.
Replacing the second observation with a correct keyed lookup also gives
6,400/6,400. Shifting every fact by one gives 0/6,400. With neither observation
nor fact, the code abstains every time. Lookup and abstention are programmed.
There is no learned retrieval policy, source verification or teacher in this test.

## Can a learned encoder recover that structure?

[Experiment](../../experiments/dial_encoder.py) · [Scores and covariance spectra](dial-encoder.json)

The sensor mixes both dials through 64 fixed random channels and a saturating
nonlinearity. A 32-unit MLP encodes eight latent coordinates. The training loss
combines one-step latent prediction and a covariance penalty. Both sides share
the same encoder. For fair comparison we refit linear dynamics and a linear
dial readout on the 20 known states for every encoder. The readout gets labels
after training. It has no influence on the encoder.

| Exact accuracy from matching starts after eight moves | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Frozen initialization | 13.0% | 17.5% | 8.5% | 13.0% |
| Learned encoder | 32.4% | 3.8% | 15.9% | 17.4% |
| Exploratory whitening during training | 26.9% | 34.6% | 10.4% | 24.0% |

**Failed.** The stated bar was 90% in every seed and ten points above
initialization on average. The initial run averaged 17.8%. The table uses the
repeat with diagnostic logging. Small numerical changes affect the readout of
near-zero latent coordinates. In seed 1 every covariance eigenvalue is below
0.00001. In the other two seeds roughly four dimensions survive.

Whitening was added after observing that failure. It keeps all eight directions
active in these runs, yet eight-step performance is weak. The sensor can also
be hard to decode before any moves. Next separate errors in observing a novel
state from errors in learned dynamics by starting a rollout from a known state
and measuring the first step at which it fails.

## Text and visuals

The demo uses the supplied state structure. Each text segment and canvas share
one row and segment index. The UI passes that step's vector to a worker using
OffscreenCanvas. The worker paints a fixed palette weighted by latent activity.
The text uses a simple readout. Neither output is a trained generator.
In one headless Chromium smoke test all 103 canvases painted. Submitting a burst
of 100 actions took 9.4 ms on Terminus. A repeat with the [reusable browser check](../../tools/check_dials.cjs) took 22 ms. This measures dispatch and DOM work,
not a bound on display latency or a comparison against text alone.

## Reproduce from the checkout root

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.dials
XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.dial_encoder
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_dials.py
```
