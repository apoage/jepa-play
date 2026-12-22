# JEPA-play

A holiday side project, purely experimental. Build the smallest thing that answers one question, on the hardware that is here.

**The idea.** A very small JEPA-style model as an inner world: it reads text and looks at simple pictures, predicts the *meaning* of the
answer, and a small mouth says it and draws it at the same time. Show it a ball on the left, or tell it "ball left", and it answers with both.
It learns whatever world it is trained on.

**The question.** Can it climb from associations to relations to deduction, and does thinking longer ever beat answering straight away?

## Start here

1. [`ideas/07-left-or-right.md`](ideas/07-left-or-right.md): the first experiment. No training. Does the teacher know left from right?
2. [`ideas/06-ladder.md`](ideas/06-ladder.md): the plan. Generated cards, four levels, tests.
3. [`notes/scout/things-that-fooled-us.md`](notes/scout/things-that-fooled-us.md): 15 questions to ask before believing a good result.

## Ideas

| File | What | Role now |
|---|---|---|
| `07-left-or-right` | test the teacher's embeddings | **first experiment** |
| `06-ladder` | association, relation, deduction, transfer on generated cards | **current plan** |
| `08-map-and-giant` | Pirate JEPA: tiny navigator, ignorance map, hallucination fee, knowledge on disk | its test 1 is the no-training baseline for 06; rest from new year 2027 |
| `05-toddler-school` | Python as physics, LLM as playmate, reward for the mouth only | later |
| `04-inner-world` | the full system: ears, eyes, thinking core, mouth | the big picture |
| `01`, `02`, `03` | distil, speak, imagine | the original three-part plan, folded into 04 and 06 |

## Status

2026-12-22: ideas, reading list, scout reports and the coding skeleton are done. **No toddler exists yet.** The only training so far is a two-epoch smoke test
of someone else's code (`notes/2026-12-21_jepax-smoke.md`), which shows that the JAX stack runs and nothing about learning.

Open decisions:
- 07 needs about ten reference vectors from the official EmbeddingGemma 2, whose own example uses PyTorch. Allow a throwaway environment
  once, or mark the results "port not verified"?

## Rules

- **JAX, no PyTorch** (owner, 2026-12-21).
- **Do not trust something because it is new.** New parts get used once they pass a small test. "Flex drafted" = new, unproven, good vibe.
- No result without the config and the seed, and for planning tasks the goal rule that produced it.
- Reward trains the mouth, never the core.
- Paper metadata comes from the arXiv API, never from memory: `research/search/parse_arxiv.py ids <ids>`, then `build_index.py`.
- A paper is `metadata only - not read` until someone writes a note for it under `notes/`.
- Local open models only for now.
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
jepa_play/     the code (empty so far)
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
