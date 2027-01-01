# Knot

**[Start with the research tree](research-tree.md)** · [Offline browser view](research-tree.html) · [Results from rounds 196–217](notes/results/rounds-196-217.md)

[Try Register-v0](demos/register-v0.html). Change the goal or exchange two instructions, then compare honest, missing and misleading replies to the same question. The offline replay uses recorded predictions. The host chooses the question. [See the limits and run locally](demos/register-v0.md).

Knot is an experimental family of compact recurrent intelligence models exploring how much reasoning, memory and autonomous control can emerge within a small parameter budget. The owner's words for the aim: "we are not compressing knowledge we are constructiong raw inteligence loop (knot)" (26 December 2026). [The spine](ideas/00-spine.md) collects what the owner said, dated.

Our compact working-memory controller occupies approximately **64 KB** and demonstrates learned working-memory operations and delayed decision-making in controlled synthetic environments. The project is developing toward predictive world modelling, expandable external knowledge and simultaneous textual and visual expression.

**Experimental result.** A larger controller with a frozen recurrent JEPA learned to retrieve evidence after a delayed goal. Two of three fits solved all 1,792 early and late episodes on each device. The third made an unsupported answer, so the public flagship stays unchanged. [See the joint training results](notes/results/joint-timing.md).

[Watch the same experimental controller with a delayed or missing goal](demos/knot-goal-retention.html) · [Retention test and limits](notes/results/goal-retention.md)

[Download the flagship](https://huggingface.co/apoage/Knot-GRC-16K) · [Open the roadmap](roadmap.html) · [Research journal](RESEARCH-JOURNAL.md) · [Capability reports](notes/capabilities/README.md) · [Experiment results](notes/results/)

[30 December capability report](notes/capabilities/2026-12-30.md) · [Inspect a learned bookmark decision](notes/results/return-choice.md#reproduce)

**Experimental controller · 12,737 active parameters.** A recurrent policy learned when to inspect two hidden signs, compare them and abstain if evidence was missing. Each of three imitation-trained fits passed 6,912 controlled episodes. A hand-written rule tied them. Adding the predictive objective reduced reliability on longer gaps. [See the paired results and build the interactive replay](notes/results/missing-inspection.md) or [try a separate 33-weight rule on your own literal labels](notes/results/label-stream.md).

## Try the flagship

**Knot-GRC-16K** navigates a small graph, saves its position, backtracks, requests evidence and decides whether to answer. In the six-case example the same checkpoint abstains when a link is missing offline, follows a valid reply after one read and abstains when replies conflict.

[Open the six-case visual replay](demos/knot-grc-16k.html). To regenerate it in the project environment, download the [released NPZ](https://huggingface.co/apoage/Knot-GRC-16K/resolve/442274132f4c6f85f3794f07d63351360cec0101/combination_mixed_s2902.npz) to a temporary directory. The demo checks the file digest before loading it.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m demos.flagship \
  --checkpoint /tmp/combination_mixed_s2902.npz --out /tmp/knot-replay.html
```

Use the [six-case example and checkpoint](https://huggingface.co/apoage/Knot-GRC-16K#run-one-checkpoint) or open the [earlier interactive controller replay](demos/learned-operations.html) without installing anything. Each replay step has a color tile derived from recurrent state.

## Try the evidence reader

[Knot-Witness-5.7K](https://huggingface.co/apoage/Knot-Witness-5.7K) is a separate experimental specialist. Give it a chain of typed records. It can follow links, open an optional page, ask a second source about a key, then answer or decline. Each action has a visual tile showing its query state. The [release files](https://huggingface.co/apoage/Knot-Witness-5.7K/tree/4abe35f5357f9079d7a620ada05f8345d910d9db) include the weights, offline CPU runner and eight examples.

From the downloaded model directory with its listed dependencies, try changing a single record.

```bash
python run.py --output agree.html
python run.py --witness 'D = blue' --output conflict.html
python check.py
```

The first run answers **green**. The second declines. The model learns when to ask. Python supplies the lookup and comparisons. A bad earlier link can redirect both the check and the answer. In synthetic trials where both sources repeated the same wrong answer, the released fit gave an unsupported answer in 3,066 of 3,072 cases. See the [scorecard and controls](https://huggingface.co/apoage/Knot-Witness-5.7K#evaluation-of-the-shipped-weights).

## Replay a joint register and route decision (provisional)

This checks wiring, not learning or transfer. The host generates small train-only
panels with a separate fixture seed, initializes J31 and plants a probe bias in
P41. No fit, sealed worlds, teacher or downloaded weights are needed. From the
checkout with the project environment installed:

```bash
export JAX_PLATFORMS=cpu
work=$(mktemp -d)
JOINT=$(.venv/bin/python -m demos.a4b joint-fixture --output "$work/plant")
.venv/bin/python -m demos.a4b replay --bundle "$JOINT" --seed 41 --task register,route --retrieval off,on --modes all --worlds both --cases first-per-stratum --output "$work/replay"
```

The first case is a failure: the planted policy tries probe 1 while disconnected.
It pays zero and gets no report. The host supplies the alternatives, prices,
clock, lookup, scoring, written controls and narration. `text.jsonl` gives each
case's forecasts, action, bill, reply, outcome and truth. `-2` in the trace means
no action/report at that stage; a missing reply is `-1`. Row `response_id` in
`tiles.npy` is the corresponding RGB tile. `failures.json` names the first strict
failure per cell or null. `receipt.json` compares text and actions with rendering
off, on and blocked until text completes, and reports pre-drain case latency.
This is not the [joint acceptance test](notes/results/jx-joint-protocol.md).

For an independently sealed cohort the same command takes a JXV-1 JSON bundle
with `version` set to `JXV-1`, `kind` set to `held`, `fits` and `worlds` directories
relative to the bundle, `cohort_id`, `manifest_sha256` (worlds), `checkpoint_sha256`
(31-41-J+P) and `gate_sha256`. Use the retained `--bundle-sha256` or adjacent
`.json.sha256` pin and the reviewed `JX_ADMISSION_SHA256`. The full JXE cohort
must pass admission before either held panel can open; otherwise replay exits 2.

## Watch the controller change its mind

[Open the interactive correction replay](demos/knot-dual-memory.html). Try a brief correction with **dual**, then **cold**. Both use the same weights. Dual keeps a second recurrent state ready before the correction arrives. Cold starts that state from the original plan at the moment of change. The switch is hand-written.

On the first panel, the dual controller preserved all 5,376 ordinary action sequences and solved 255 of 256 visible replacements. **All three fits failed a fresh replication.** When a replacement was hidden, the primary fit continued to answer using the old goal. [Read the evidence and limitations](notes/results/dual-memory.md). The replay shows recorded development examples.

## Which model should I use?

| Model | What it does | Evidence and limits |
|---|---|---|
| [Knot-GRC-16K](https://huggingface.co/apoage/Knot-GRC-16K) · public reference | 15,727 FP32 values, 32 state values. Chooses seven operations with memory connected or offline. | [Selected seed 2902](notes/results/persistence.md) passed 1,344 memory episodes. Four of six fits passed the full test. |
| [Knot-Witness-5.7K](https://huggingface.co/apoage/Knot-Witness-5.7K) · public specialist | 5,721 FP32 values. Predicts a [next query](notes/results/foreign-reply.md) and can ask for corroboration. | On wrong first records with an honest second source it gave three unsupported answers in 3,072 trials. A scripted equality guard gave zero. |
| [Learned memory controller](jepa_play/memory_controller.py) · research candidate | 16,023 stored FP32 values (64,092 bytes), 64 state values. A learned scalar writes observations. A learned readout uses a supplied similarity to adjust seven action scores. | [384/384 delayed groups](notes/results/learned-read.md) at fixed preview timing. [Moving the start marker](notes/results/shifted-start.md) reduced success to 1/384. Missing goals can trigger unsupported answers. |
| [Recurrent JEPA](jepa_play/predictive.py) · experimental | Encodes observation history, predicts future representations for two possible actions and compares predictions with a goal. | [384/384 grouped choices](notes/results/predictive-choice.md) on each device, supervised comparison 373/384. Python supplies the approach and two possible continuations. The destinations repeat earlier previews. |
| [Live predictive controller](notes/results/live-predictor.md) · experimental | Combines a frozen recurrent predictor with a seven-action policy. Uses 84,038 FP32 values and 144 state coordinates. | Passed 384/384 late-goal groups across two machines. One early-goal timeout blocked promotion. The same policies made [98 unsupported answers in 8,064 memory trials](notes/results/predictor-memory.md). |

The controllers use supervised action demonstrations. The JEPA learns from observed consequences. The results belong to different checkpoints. These tasks have yet to demonstrate general reasoning or language understanding. Storage counts exclude the simulator, runtime and external knowledge.

## How the predictive model works

A shared observation encoder feeds a recurrent context encoder. An action-conditioned predictor estimates the representation of the destination. A moving-average target encoder provides the training target with gradients stopped. SIGReg encourages diverse online representations. The model learns from observed consequences without the goal or correct-action labels in the predictive loss.

The [paired environment](experiments/predictive_world.py) executes both branches from the same history. A supervised comparison trains on the same batches and receives the correct actions. The [evaluation](experiments/predictive_eval.py) checks strict paired choices, representation collapse, reversed actions and action averaging. The target encoder and unused comparison head are accounted for separately.

The predictor uses 63,824 active online parameters plus a 4,256-value target encoder. Correct choices on this task demonstrate action-specific recall. A hand-written rule that saves both previews also succeeds.

In a [second environment](notes/results/mixed-destinations.md), the destination combines two earlier observations. Changing only the other observation shifted the prediction toward the correct new destination. A rule using only the selected observation also solved the choice task, so choosing correctly alone cannot show whether the model used both.

With the locked environment and local GPU lease, choose fresh output directories and run from the checkout root.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
orch-res run gpu -- .venv/bin/python -m experiments.predictive_fit --width 112 --out .data/knot/fit
orch-res run gpu -- .venv/bin/python -m experiments.predictive_eval --fit .data/knot/fit --out .data/knot/eval
```

## Goal

**The model owns the computational trajectory.** This is the objective. The core
must decide what to predict, inspect or retrieve, when to reconsider, and when
to stop. Knowledge can grow outside the model. Reasoning stays inside it.
Compare structure and scale under matched training budgets.

Build a small JEPA-style world model that can reason and plan on its own. It should work with the large teacher offline and the external knowledge store disconnected. When it lacks a fact, it should recognize the gap.

A large LLM, local or one the owner may use, can teach the core during training. We also want two things from it offline: knowledge, extracted into a searchable store of facts and relationships, and the machinery of thinking itself, taken as trajectories without the knowledge and imprinted into the core's weights. With that store connected, the core decides what to retrieve and how to use it. Neither mode runs the large LLM at query time.

**Every response has a visual stream.** Associate each text segment (one token or a block of tokens) with a visual expression of its latent state. A colorful smudge is a valid result. A lightweight renderer can display it while the model speaks. Reasoning and text generation must never wait for rendering. More elaborate rendering, including diffusion, is optional.

Later, use the same segment boundaries to synchronize text-to-speech playback with the visuals. Show each segment's visual while its words are being read aloud.

**How we'll tell.** Test the same core with retrieval off and on. Measure what it can solve independently, what retrieval adds, and whether it recognizes missing information. Check that every segment has a corresponding visual and measure the impact on text latency and throughput. Recognizable images are optional.

**The question.** Can it climb from associations to relations to deduction, and can one small core that chooses its own next move do what a larger one does?

## Research roadmap

See the [current goalposts](research-tree.md), [research thesis](ideas/10-research-path.md) and [historical audits](notes/research-history.md).
The immediate question is whether one core can choose, revise and stop its own
actions. The [architecture](ideas/09-the-knot.md) and [direct weight construction
proposal](ideas/11-weight-space-programming.md) describe the longer-term hypothesis. [The spine](ideas/00-spine.md) holds the owner's words behind all of it, and says where the work went.

The [research roadmap](roadmap.html) is a local HTML page. Open it in a browser
from your checkout (GitHub shows only its source). On Linux, run this from the
repository root.

```bash
xdg-open roadmap.html
```

## Try the offline navigator

The [guarded terminal demo](notes/results/guarded-demo.md) uses the frozen
local bundle by default. The second name shows the kind of answer you want.
With the required local files in place, try the same question twice.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.guarded_demo Kabul Albanian
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.guarded_demo Kabul Albanian --connected
```

The offline navigator reports a gap. With the local evidence store connected,
it follows Kabul → Afghanistan → Afghan. Both modes show a tile for each
response segment. Add `--plain` for ASCII output.

### Fit and visualize a navigator

Give it a name and a second name that exemplifies the kind of answer you want.
The first command fits the small model on 40 familiar triples, then answers
without the teacher or external store. Paris leads to France and then French.
The second command uses the local atlas and previously exported Glimmer vectors
on Terminus. Both commands print each step and write a PPM color tile per segment.

```bash
OPENBLAS_NUM_THREADS=1 orch-res run gpu -- .venv/bin/python -m experiments.live_expression --demo Paris German --output-dir /tmp/jepa-paris
OPENBLAS_NUM_THREADS=1 orch-res run gpu -- .venv/bin/python -m experiments.live_expression --demo Reykjavik German --connected --output-dir /tmp/jepa-iceland
```

The [offline comparison](notes/results/offline-core.md) tests recall, two-step
plans, unknown names and corrupted adjective links. The [live benchmark](notes/results/live-expression.md)
checks text and tile coverage and measures producer latency. Colors express
the predicted state, so two names that play the same role can look alike.

### Try a clarification in the terminal

The [interactive demo](notes/results/ask-example.md) shows a small color tile
for each step. It loads the [saved navigator](notes/results/offline-bundle.md)
from `.data/j91/navigator.npz`. Connected mode also needs
`.data/checked-evidence.json` and the local Glimmer token exports under
`.data/glimmer-tokens/`. These files stay outside Git.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.ask_example France Berlin
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.ask_example Albanian Algiers --connected
```

The first command returns Paris. In the second, the navigator recognizes
Albanian but lacks evidence for Algiers. Enter `Luanda` as another example
of a capital to see the two steps through Albania to Tirana. Press Enter
without typing to decline. Add `--plain` for text-only terminals.

### Live two-option menu demo (J134)

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.menu_demo --plain France Berlin
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.menu_demo --plain Albania Algerian --connected
```

The first command loads only `.data/j91/navigator.npz` and answers Paris.
Offline mode declines requests about unfamiliar entities.

The second command uses the local evidence store and asks you to choose
between Amsterdam and Australian. Enter `1` for the nationality example to
get Albanian. Enter `0` for the capital example and the demo withholds the
answer because it cannot verify the evidence. Any other input ends the
exchange. Remove `--plain` for color tiles.

The menu appears when the navigator can verify the source and offer two
familiar examples for an unknown goal. Your choice supplies the goal.
This demo uses a fixed set of relationships and prefiltered evidence.

### Run with compact evidence

Build the evidence file once on Terminus. The demo then needs the file and
the presented atlas facts. It fits the local core at startup and can run
without the large Glimmer exports. Both lookup directions must agree before
the evidence check can allow a capital or adjective link.

```bash
OPENBLAS_NUM_THREADS=1 orch-res run gpu -- .venv/bin/python -m experiments.compact_evidence --build .data/checked-evidence.json
OPENBLAS_NUM_THREADS=1 orch-res run gpu -- .venv/bin/python -m experiments.compact_evidence --demo Reykjavik German --evidence .data/checked-evidence.json --output-dir /tmp/jepa-checked
```

The [compact evidence benchmark](notes/results/compact-evidence.md) covers
55 countries. The file records predicted name states and approved pairs for
that vocabulary. It carries relation information and can veto a lookup.
Deleting a fact still leaves the navigator unable to retrieve it.

## Compare offline and connected plans

The [plan stream demo](notes/results/plan-stream.md) fits two local actions from
unlabelled examples. It runs the same 12 synthetic goals with and without
retrieval. Each text step gets a color tile from the predicted state. A refusal
shows the starting state. The planner searches a fixed three-step grammar.

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.plan_stream --demo-dir .data/plan-stream --show-text
```

Open `.data/plan-stream/index.html` to compare each pair. The benchmark rewrites
its local result files, including timings. Leave off `--show-text` to exclude
terminal output from the measurement.

## Browser demos

Open the [learned controller](demos/learned-operations.html) or the
[directly authored controller](demos/operation-viewer.html) in a browser.
Both replays use the same two development worlds. The final link is missing
in the second world. Each operation has a color tile from the controller’s
32-dimensional state. The labels are templates and playback speed is
illustrative. Both viewers work offline as shipped.

Regenerate the authored replay with
`JAX_PLATFORMS=cpu .venv/bin/python -m demos.build_operation_viewer`.
For the learned replay, append
`--aligned .data/j273/first/checkpoints/aligned_s1801.npz` after reproducing
[J273](experiments/comparison_features.py). The generator verifies the
checkpoint fingerprint before labeling the replay.

After a fresh checkout, build the local demo files on Terminus. Fitted parameters stay out of Git.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.harvest --saved
XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.dials
```

Open the [offline atlas](demos/atlas.html) locally to follow a two-step lookup through saved Glimmer facts. The [results](notes/results/harvest.md) cover familiar facts, disconnected memory and deliberately incorrect evidence.

For direct access to frozen weights, see the [Glimmer benchmark](notes/results/glimmer.md), [relation tests](notes/results/relations.md) and [multi-token follow-up](notes/results/multitoken.md).

Try [Two dials](demos/dials.html) locally to see the text and visual stream together. The [experiment report](notes/results/dials.md) compares a supplied state representation with a learned encoder.

1. [`ideas/07-left-or-right.md`](ideas/07-left-or-right.md): ran on 2026-12-23. The side is in the teacher's picture vector; plain comparison with captions misses it.
2. [`ideas/06-ladder.md`](ideas/06-ladder.md): generated cards, four levels. Levels 1 to 3 pass in sentence forms the model knows; chaining facts fails.
3. [`notes/scout/things-that-fooled-us.md`](notes/scout/things-that-fooled-us.md): 15 questions to ask before believing a good result.

## Ideas

[The spine](ideas/00-spine.md) holds the owner's words, dated, and says where each idea sits and where the work went. "Role now" is maintainer bookkeeping.

| File | What | Role now |
|---|---|---|
| [00 · The spine](ideas/00-spine.md) | the owner's vision in their own words: inner world, mouths, ladder, toddler loop, knowledge outside, the knot, extraction, one small model | read first |
| [10 · Research path](ideas/10-research-path.md) | action selection, control of the loop, memory and expression | **current plan** |
| [12 · A knot of thinking paths](ideas/12-a-knot-of-thinking-paths.md) | take thinking paths from large models into the knot, with knowledge and action endpoints | current goal |
| [13 · Trading space for time](ideas/13-trading-space-for-time.md) | one small core re-used over time instead of a larger one | open hypothesis |
| [09 · The knot](ideas/09-the-knot.md) | recurrent reasoning and trainable specialist interfaces | architecture hypothesis |
| [11 · Weight-space programming](ideas/11-weight-space-programming.md) | write circuits directly and compare with learning | tested in branch worlds |
| [06-ladder](ideas/06-ladder.md) | association, relation, deduction, transfer on generated cards | the yardstick: levels 1 to 3 pass in known sentence forms, chaining fails |
| [08-map-and-giant](ideas/08-map-and-giant.md) | Pirate JEPA: tiny navigator, ignorance map, hallucination fee, knowledge on disk | knowledge outside; retrieval built first (tree branch B) |
| [05-toddler-school](ideas/05-toddler-school.md) | Python as physics, LLM as playmate, reward for the mouth only | never run as a loop; its rule is in force |
| [04-inner-world](ideas/04-inner-world.md) | the full system: ears, eyes, thinking core, mouth | the spine itself; first parts built on 23 December 2026 |
| [07-left-or-right](ideas/07-left-or-right.md) | test the teacher's embeddings | ran on 23 December 2026: the side is in the picture vector |
| [01](ideas/01-distil-llm-embeddings-into-jepa.md), [02](ideas/02-speak-language-decoder-on-jepa-latent.md), [03](ideas/03-imagine-llm-in-the-planning-loop.md) | distil, speak, imagine | world-building data, the text mouth, and a historic toy |

## Rules

- **JAX, no PyTorch** (owner, 2026-12-21).
- **Do not trust something because it is new.** New parts get used once they pass a small test. "Flex drafted" = new, unproven, good vibe.
- No result without the config and the seed, and for planning tasks the goal rule that produced it.
- Reward trains the mouth, never the core.
- Paper metadata comes from the arXiv API, never from memory: `research/search/parse_arxiv.py ids <ids>`, then `build_index.py`.
- A paper is `metadata only - not read` until someone writes a note for it under `notes/`.
- The core that answers is small and local. Teachers and donors may be any model the owner may use and publish from (owner, 29–30 December 2026).
- The GPU is shared with other projects: take the lease (`orch-res run gpu`) for anything that trains.
- Other people's papers, weights, datasets, transcripts and source code stay out of git unless their licence clearly allows it.

## Hardware and environment

- 1x RTX 3090, 24 GB, driver 580.196.07.
- `.venv` (Python 3.12): jax 0.12.2 with the CUDA 12 plugin, equinox 0.13.8, optax 0.2.9, grain 0.2.19. `pyproject.toml` and `uv.lock` pin the core packages.
- **Do not upgrade JAX casually.** The release after 0.12.2 is set to refuse CUDA 12 on this card. Move to `jax[cuda13]` first, as its own job,
  and rerun the smoke test.
- Set `XLA_PYTHON_CLIENT_PREALLOCATE=false`, or JAX takes about 75 % of the VRAM up front.
- `third_party/jepax` is a source of parts, not the base. Known problems: the EB-JEPA ViT path crashes, `--bfloat16` is float32 again after
  one step, and I-JEPA training does not shuffle.

## Run the tests

```
UV_PROJECT_ENVIRONMENT=.venv-dev uv sync --locked      # add --extra cuda13 for a recent NVIDIA card
JAX_PLATFORMS=cpu .venv-dev/bin/python -m pytest -q
```

The code is not installed as a package on purpose, so every git worktree tests its own copy. Do not run a plain `uv sync` next to an
older `.venv` that holds extra packages: it removes whatever is not in the lock file.

## Layout

```
jepa_play/     model, data generation and evaluation code
tests/         pytest, runs on CPU
ideas/         one file per idea: question, smallest test, metric, what would falsify it
notes/         dated notes on things read and run
notes/scout/   scout reports: tricks from Trader, recent JAX tools, things that fooled us (`-2` = second, less checked run)
research/      papers.json (62 curated papers), README.md (reading list), search/ (queries and raw hits)
smoke/         config and logs of the jepax smoke test
tools/         torchvision shim, so jepax runs without PyTorch
prompt search.md   the prompts behind two of the scout reports
```

Not in git: `.venv`, `.data`, `.checkpoints`, `third_party` (jepax, Apache-2.0: clone it from `sugolov/jepax` at 97964a9).

Trader is the older project, published as [Poppy](https://github.com/apoage/Poppy).

## Licence

MIT, for what was written here. `research/` holds arXiv metadata and abstracts, which belong to their authors and arXiv.

## Where it came from

The video [JEPA Is this the End of LLMs?](https://www.youtube.com/watch?v=Kk25mhGvTsU) (Kai, 21 Dec 2026). What is still useful from it:

- The models are small enough for a 3090: ViT-Tiny and ViT-Small in SADL, 15M parameters in LeWorldModel.
- Collapse was hiding under a BatchNorm layer in the projector. Watch the encoder, not the projector.
- Changing only the goal rule moved LeWorldModel from 84 % to 8 %. Hidden settings can matter more than the method.

These are the video's claims. `research/video-claims-check.md` says which ones the abstracts support.
