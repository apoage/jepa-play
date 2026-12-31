# JEPA-play

Start with the [research tree](research-tree.md). Each task needs a tree node.
One task means one node, one line and one job (research, build, test or review).
Record the ID, job, kind and question before work. The reviewer is never the
builder. A goalpost moves only when its node closes. Agents may suggest new
branches. Only the owner adds them. Every “works” entry states what the harness
supplied. Stop and tell the owner when blocked, or when nothing has landed in
12 hours or 10 jobs, whichever comes first.

## Research direction

**The model owns the computational trajectory.** Read [the knot](ideas/09-the-knot.md),
[research path and governance](ideas/10-research-path.md) and
[weight-space programming](ideas/11-weight-space-programming.md) before choosing
a round. These supersede the historical ladder where priorities differ.
Start with reliable action selection, then recurrent control, then memory and
expression in one frozen core. Record every choice made by the harness. Read
relevant research notes before proposing mechanisms. Keep authorship, feedback,
training and emergence claims separate.

Follow the [project goal](README.md#goal). The small JEPA core should reason
and plan independently, including with external memory disconnected. A large
local LLM may teach it and supply knowledge offline. Neither standalone nor
retrieval-assisted inference should run the large LLM. Compare the same core
with retrieval off and on, including cases with missing information.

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

Call unfinished work "unpublished". Use "private" only for the exclusions above.

**Agents cannot create lasting holds.** Record any new restriction with its author,
date and reason, and show it to the owner the same day. Without owner confirmation
it expires after 24 hours. Never copy an unconfirmed hold into a handoff as a rule.
This does not lift owner decisions, resource leases, safety gates or a refusal by
an approval check. If a check refuses something permitted here, do not work around
it. Tell the owner the same day and quote the refusal.

## Landing and data integrity

Outside review is required for the flagship, releases and closing a node.
A smaller result may land marked **provisional** after a local recheck.
Run related tests for each landing and the full CPU suite once per batch.
Never change data silently. Removal requires prior owner approval. Report what
was removed, how much, why and by whom. Preserve negative results and gates.

## Experiment rules

- Use JAX, no PyTorch. Use local open models. Reward trains the mouth only. Keep decoder gradients out of the core.
- Start with the smallest test that can answer the question. Check for leakage, compare with simple controls and state the success criterion before scoring held-out data.
- Record config, seed and, for planning, the goal rule. Report negative results and distinguish inconclusive comparisons from evidence of equivalence.
- Get paper metadata through `research/search/parse_arxiv.py ids <ids>` and `build_index.py`. Label papers `metadata only - not read` until there is a reading note in `notes/`.
- Keep weights, datasets, caches, checkpoints and third-party downloads out of Git. Respect licenses.

## Scheduling and verification

Follow the [governance checklist](ideas/10-research-path.md#research-governance).
Run independent lanes in isolated worktrees with disjoint files and output paths.
Log dependencies, machine, resource allocation, baseline and status. Check live
lanes, quota, load and memory first. Queue ready workers as described below. Bound Git,
compilation and numerical threads. Never overlap expensive full CPU suites.
Only train concurrently on distinct physical GPUs under exclusive leases.
Respect serialization by existing managers. Use RO02 for eligible independent
work under its wrapper. Apply the same review and publication safeguards to
remote results. Recheck results independently under the landing rules above.
Audit after five research rounds and refresh
the accounting and HTML roadmap every ten. Preserve historical entry points.

## Local development on terminus

Terminus has an AMD EPYC 7643P (48 cores, 96 threads, 256 MiB L3),
HUANANZHI H12D-8D board, 512 GB class RAM, 128 GiB swap, 4 TB combined
NVMe and 15 TB nominal HDD capacity. Check the target filesystem's free
space before staging. The GPU is a single 24 GB RTX 3090.

Submit independent prepared workers directly to `orch/dispatch.sh` with
`WAIT=1` after checking quota, ownership, dependencies and duplicate jobs.
Let the dispatcher manage capacity. Keep its waiting process in the background
and record the session until it starts or exits. A pending launch may have no
job log yet. Check the session before retrying. Exit 75 can indicate a timeout
or refusal, so inspect its reason before resubmitting. Use `HEAVY=1` for
CPU-heavy lanes. Queue leased jobs with the resource manager directly.

Use measured headroom instead of a fixed load-average cutoff. These local
starting defaults apply to directly executed work outside managed queues. The private orchestration helper
`orch/terminus-ready light` or `heavy` implements them when available.
Add `--wait` to recheck. Revisit these defaults if responsiveness changes.

| Additional workload | Minimum idle CPU over 2 s | Minimum available RAM | Maximum CPU some PSI (10 s) |
|---|---:|---:|---:|
| Small local command | 10% | 32 GiB | below 35% |
| Heavy local computation | 25% | 64 GiB | below 20% |

For both require 10-second full I/O pressure below 5% and some memory
pressure below 1%. Monitor interactive responsiveness and pause new work
during sustained stalls. Keep Git and compilation bounded. Check actual
leases separately, including heavy and CPU worker slots where applicable.
Local CPU contention alone need not block an independent RO02 job when
staging is lightweight. Keep one full local CPU suite at a time.

The checkout is normally `~/jepa-play`. Run from the checkout root. Check
`git status --short --branch` first and preserve existing work, including untracked experiments.

Run the CPU suite with the existing environment.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q
```

For a fresh checkout use a separate environment. Plain `uv sync` can remove
extra packages from an existing environment.

```bash
UV_PROJECT_ENVIRONMENT=.venv-dev uv sync --locked
JAX_PLATFORMS=cpu .venv-dev/bin/python -m pytest -q
```

The shared RTX 3090 has 24 GiB. Run local training under the GPU lease and
disable JAX preallocation. This example checks device discovery under the lease.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -c 'import jax; print(jax.devices())'
```

Keep the working CUDA 12 environment separate from `.venv-cuda13`. Check
[CUDA smoke tests](notes/cuda13-smoke.md) before upgrading JAX. For teacher
inference see [teacher GPU settings](notes/teacher-gpu.md) and `.venv-teacher-gpu`.

## Remote training on RO02

See the [verified native GPU library versions and smoke check](notes/ro02-native.md).

Use `~/bin/orch-ro02` (source `~/orch-kit/ro02.sh` on terminus). The wrapper's
`HOST` identifies the SSH destination. Read the remote `~/HOUSE-RULES.md`
before running jobs. It is authoritative for scheduling, services and storage.

- Prague time, weekday evenings from 18:00 and all weekend. Experiments are stopped at 07:20 every weekday. The wrapper targets 07:10. Save results and checkpoints ahead of the cutoff.
- Use the `ro02` lease and remote `exp` for all experiments. The wrapper handles both. The machine has 64 cores and 503 GiB RAM. Experiments share a cap of 32 cores and 256 GiB.
- Never interrupt VirtualBox, bitcoin-core or access their data. Leave production services alone.
- Verify devices with remote `nvidia-smi -L` before selecting a GPU. On 2026-12-24 one CMP 170HX (64 GiB) and two RTX 3090s (24 GiB each) were visible. The server notes list a third 3090. Do not assume fixed indices or pooled VRAM.
- Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` and explicitly select `CUDA_VISIBLE_DEVICES` in the remote command. Prefer BF16 for mixed precision. Verify remote Python, JAX and device compatibility before training.
- Check `df -h /media/docker` and leave at least 15% free. Use `/media/docker/work/jepa-play/<run>/` for jobs. The project README starts with owner, purpose and deletion conditions. Reuse existing models, keep latest and best checkpoints only, and clean up scratch. No snapshots.

Wrapper syntax, with paths and command supplied for the specific job.

```bash
orch-ro02 jepa-play "$staging_dir" -o "$local_results" -- "$remote_command"
```

**Stage only required code and inputs.** The wrapper copies the source directory
including most hidden files. Never pass the whole checkout. Keep credentials,
private files and local environments out of staging. Only `./out/` comes back.
The wrapper removes remote scratch on exit, even if retrieval fails. Plan
separate durable storage under the project directory for irreplaceable checkpoints.

## Local orchestration

When present, read `orch/PROFILE.md` for project restrictions and
`orch/ORCH.md` and `orch/DISPATCH.md` for dispatched work. These are local,
gitignored files. Dispatched workers stay in their worktree and designated
hand-back, leave commits and pushes to the lead, and avoid unrequested installs.
Never print secrets or include them in logs or reports.

## Capability delivery

Keep a runnable flagship and a versioned experimental challenger. Preserve historical checkpoints and benchmark gates. Pair each cycle with a capability to deliver. Maintain the recurrent controller and an independent JEPA track with context and target encoders, action-conditioned latent prediction and collapse checks. Gate B does not block predictive experiments. Start with the 16K reference and measure justified 64K, 256K and 1M comparisons, including active and stored parameter counts. Keep teacher, external memory and evaluator contributions explicit. Lead README and release cards with working examples and tested capabilities. Record failure history in the research journal and retain deployment-relevant limits on each card.

## Capability-first governance

Track one flagship checkpoint and separate versioned challengers. Before a
branch starts, name the reusable behavior it should add to the flagship,
which decisions would move into the weights, and where to test transfer
outside its development environment. Count a gain only when demonstrated.
Three consecutive diagnostic rounds are the limit unless the ledger names
the architectural decision that requires more evidence.

Every 24 hours report the delta since yesterday, learned changes, decisions
transferred from the harness, generalization, a runnable example, and work
to abandon or redirect. Distinguish pending results from verified gains.
Use [capability reports](notes/capabilities/README.md) for the comparison
protocol. Keep predictive JEPA, autonomous control, teacher extraction,
scaling and flagship integration independent. At each five-round audit
and before promotion, replay the same frozen checkpoint across supported
capabilities. Record regressions, missing tests, parameters, inference cost,
and external dependencies. Treat transfer to a different task as a separate
gate from held-out seeds. Preserve the previous flagship for comparison.
