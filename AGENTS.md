# JEPA-play

Start with the [research tree](research-tree.md). Each task needs a tree node.
One task means one node, one line and one job (research, build, test or review).
Record the ID, job, kind and question before work. The reviewer is never the
builder. A goalpost moves only when its node closes. Agents may suggest new
branches. Only the owner adds them. Every “works” entry states what the harness
supplied. Tell the owner when a task is blocked and continue with the other
ready nodes. If nothing lands in 12 hours or 10 jobs, tell the owner and keep
going (owner, 31 December 2026).

## Research direction

**The model owns the computational trajectory.** Read [the spine](ideas/00-spine.md)
first: the owner's words, dated, for the whole line from the inner-world core to
extraction. Then read [the knot](ideas/09-the-knot.md),
[research path and governance](ideas/10-research-path.md),
[weight-space programming](ideas/11-weight-space-programming.md),
[a knot of thinking paths](ideas/12-a-knot-of-thinking-paths.md) and
[trading space for time](ideas/13-trading-space-for-time.md) before choosing a
round. Their priorities superseded the ladder's on 26 December 2026 (steering the
owner sent); the ladder in `ideas/06` stays the measure of what the core can do.
Control of the loop is the current bottleneck. Expression, text and a visual per
segment, is a standing requirement from the first day, not a later phase.
Extraction of thinking paths into the knot is the current goal (owner, 29
December 2026). Record every choice made by the harness. Read
relevant research notes before proposing mechanisms. Keep authorship, feedback,
training and emergence claims separate.

Follow the [project goal](README.md#goal). The small JEPA core should reason
and plan independently, including with external memory disconnected. A large
LLM, local or one the owner may use, may teach it and supply knowledge offline.
Neither standalone nor retrieval-assisted inference should run the large LLM.
Compare the same core with retrieval off and on, including cases with missing
information.

Every response must include a visual stream tied to the latent state of each
text segment (one token or a block). Abstract color smudges count. Keep rendering
asynchronous so reasoning and text generation never wait for it. Preserve segment
order and identity for future synchronization with TTS playback. Test segment
coverage and text latency. Neither diffusion nor recognizable objects are required.

- Read [Inner world](ideas/04-inner-world.md) and [Map and giant](ideas/08-map-and-giant.md) for the architecture.
- See [Ladder](ideas/06-ladder.md) for the synthetic tasks and [Things that fooled us](notes/scout/things-that-fooled-us.md) for evaluation pitfalls.
- Check [results](notes/results/), experiment scripts and recent commits for current progress.
- Reusable code lives in `jepa_play/`, run scripts in `experiments/`, tests in `tests/` and demo builders in `demos/`.

## Owner permissions

Standing approval from the owner. It covers every session and agent and stays in
force until the owner changes it. Do not ask again for what is listed here.

- **Sharing for review is approved.** Briefs, code, results, synthetic data and
  experiment details from this project may be sent to the project's reviewers,
  including Gemini through agy and GLM. "we can fully share the data ... as we do
  so already on github" (26 December 2026). "there are no worries nor limits on
  disclosure of informations" (30 December 2026).
- **Pushing verified work to the public GitHub origin is approved.** "The
  repository is intentionally public. Research code, documentation, experimental
  results, architecture and demos are intended for public distribution."
  (27 December 2026). Check outgoing changes for the exclusions below first.
- **Never send or publish** credentials, personal data, private paths, files from
  other projects or restricted third-party material. Checkpoints and datasets stay
  out of Git. Hugging Face releases need separate owner approval.

Agents do not create standing holds. Report a blocker with its author, date and
reason. Only the owner closes or forbids a job, and closed jobs are listed in one
place. A blocked task, a pending review or a publication restriction never
suspends unrelated ready work (owner, 29 December 2026). If an approval check
refuses something permitted here, do not work around it. Quote the refusal to the
owner and continue with the other steps.

## Landing and data integrity

Outside review is required for the flagship, releases and closing a node.
A smaller result may land marked **provisional** after a local recheck.
Run related tests for each landing and the full CPU suite once per batch.
Never change data silently. Removal requires prior owner approval. Report what
was removed, how much, why and by whom. Preserve negative results and gates.

## Experiment rules

- Use JAX, no PyTorch. The core that answers is small and local; teachers and donors may be any model the owner may use and publish from (owner, 29–30 December 2026). Reward trains the mouth only. Keep decoder gradients out of the core.
- Start with the smallest test that can answer the question. Check for leakage, compare with simple controls and state the success criterion before scoring held-out data.
- Record config, seed and, for planning, the goal rule. Report negative results and distinguish inconclusive comparisons from evidence of equivalence.
- Get paper metadata through `research/search/parse_arxiv.py ids <ids>` and `build_index.py`. Label papers `metadata only - not read` until there is a reading note in `notes/`.
- Keep weights, datasets, caches, checkpoints and third-party downloads out of Git. Respect licenses.

## Resources

**Terminus (this workstation) is usable while it stays stable** (owner, 31
December 2026). Do not dispatch more work when the 1-minute load is over 130 or
RAM in use is over 95 percent. `orch/terminus-ready light` checks exactly these
two numbers. Day-to-day resource management follows the swarm tooling: the
dispatcher's caps and guards, the `orch-res` leases and what `swarmtop` reports
for this repo (owner, 31 December 2026: respect its recommendations to some
extent). Run one full CPU suite at a time. Check `git status --short --branch`
first and preserve existing work, including untracked experiments.

Manage storage: clean up scratch, keep only the checkpoints you need, and tell
the owner when free space runs low, locally or on the remote work disk.

**RO02 is available within its house-rule windows** (owner, 31 December 2026):
Prague time, weekday evenings from 18:00 and all weekend. Experiments are
stopped at 07:20 every weekday; the wrapper targets 07:10. Inside a window all
cores and GPUs are usable. Use `~/bin/orch-ro02` and the remote `exp` user. Read
the remote `~/HOUSE-RULES.md` before running jobs; it is authoritative for
scheduling, services and storage. Never interrupt VirtualBox, bitcoin-core or
access their data. Leave production services alone. Verify devices with remote
`nvidia-smi -L` before selecting a GPU and do not assume fixed indices or pooled
VRAM. Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` and select `CUDA_VISIBLE_DEVICES`
explicitly. Prefer BF16 for mixed precision. Use `/media/docker/work/jepa-play/<run>/`
for jobs, start the project README there with owner, purpose and deletion
conditions, and save results and checkpoints before the cutoff.

```bash
orch-ro02 jepa-play "$staging_dir" -o "$local_results" -- "$remote_command"
```

Stage only the code and inputs a job needs, never the whole checkout. Keep
credentials, private files and local environments out of staging. Only `./out/`
comes back, and the wrapper removes remote scratch on exit, so keep
irreplaceable checkpoints in the project directory. See the
[verified native GPU libraries](notes/ro02-native.md).

The local GPU is shared: run training under the lease and disable JAX
preallocation.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -c 'import jax; print(jax.devices())'
```

Keep the working CUDA 12 environment separate from `.venv-cuda13`; see
[CUDA smoke tests](notes/cuda13-smoke.md) before upgrading JAX. For teacher
inference see [teacher GPU settings](notes/teacher-gpu.md).

Run from the checkout root with the existing environment:

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q
```

For a fresh checkout use a separate environment. Plain `uv sync` can remove
extra packages from an existing environment.

```bash
UV_PROJECT_ENVIRONMENT=.venv-dev uv sync --locked
JAX_PLATFORMS=cpu .venv-dev/bin/python -m pytest -q
```

## Orchestration

Keep the lead on main in the interactive session. Run bounded tasks as one-shot
workers, one brief per task in `orch/tasks/<ID>.md`, through
`orch/dispatch.sh <claude|agy|glm|gpt>`; the glm and gpt lanes are hermes
workers. The dispatcher holds the caps: 24 workers on the machine, 8 per
provider for claude and agy, 4 for gpt and glm (owner, 28 December 2026). A full
lane answers with exit 75; `WAIT=1 WAITMAX=<seconds>` waits for a slot.

One wake path per repo. A lead in an interactive session arms one
`orch/wait.sh 1500` background job, never two. `orch/tick.sh` is for a headless
lead under cron only. Do not run a waiter beside the knot-watch supervisor
([director guide](tools/knot-director.md)). See the fleet with `swarmtop`.

Anything meant for hermes main or another session goes to `~/hermes/mailbox.md`:
append one entry and never edit old ones; jepa-play has no `orch/mailbox`.
Workers stay in their worktree and leave commits and pushes to the lead. Never
print secrets.

Roles (owner, 21, 25 and 30 December 2026): GLM orchestrates and may be
dispatched; GPT is the research director; Gemini through agy does the ML work;
Claude is for reviews, tooling, data plumbing and documentation, never for
training or modelling work. One review round per change, builder and reviewer
from different model families, on a cheap model and never on the most expensive
one.

When present, read the local [worker profile](orch/PROFILE.md),
[orchestration](orch/ORCH.md) and [dispatch](orch/DISPATCH.md) files for
dispatched work.

## Capability delivery and governance

Track one flagship checkpoint and separate versioned challengers, keep a runnable
flagship and a versioned experimental challenger, and preserve historical
checkpoints and benchmark gates. Pair each cycle with a capability to deliver.
Maintain the recurrent controller and an independent JEPA track (context and target
encoders, action-conditioned latent prediction, collapse checks); Gate B does not
block predictive experiments. Start with the 16K reference and measure justified
64K, 256K and 1M comparisons, counting active and stored parameters. Keep teacher,
external memory and evaluator contributions explicit. Lead README and release cards
with working examples, tested capabilities, the failure history and the
deployment-relevant limits.

Before a branch starts, name the behavior it should add to the flagship, which
decisions would move into the weights, and where transfer is tested outside its
development environment. Count a gain only when demonstrated. Three consecutive
diagnostic rounds are the limit unless the ledger names the architectural decision
that needs more evidence.

Every 24 hours report the delta since yesterday, learned changes, decisions moved
into the weights, generalization, a runnable example and work to abandon or
redirect; separate pending results from verified gains. Use
[capability reports](notes/capabilities/README.md). Keep predictive JEPA,
autonomous control, teacher extraction, scaling and flagship integration
independent. Audit after five research rounds, refresh the accounting and HTML
roadmap every ten, and replay the same frozen checkpoint across supported
capabilities at each audit and before promotion, recording regressions, missing
tests, parameters, inference cost and external dependencies. Transfer to a
different task is a separate gate from held-out seeds. Preserve the previous
flagship for comparison.
