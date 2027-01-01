# A4b frozen replay

A4V | A4b | build/M | Can digest-bound replay emit every latent tile without blocking text?

Provisional implementation task; no fit, node closure or learned capability claim.
The host supplies frozen winner displays, truth/service, case order, narration,
clock and color mapping. No decision moves into weights. A4H tests transfer.

## Run

Run from the checkout root with the existing environment. Use a fresh output
directory on every invocation; the CLI refuses to overwrite a replay. Put all
generated arrays, bundles and receipts outside Git.

```sh
P=/path/to/existing/.venv/bin/python
JAX_PLATFORMS=cpu "$P" -m demos.a4b fixture --output "$SCRATCH/bundle"
JAX_PLATFORMS=cpu "$P" -m demos.a4b replay --bundle "$SCRATCH/bundle/bundle.json" --seed 41 --task register,route --retrieval off,on --modes all --worlds both --cases first-per-stratum --renderer blocked --output "$SCRATCH/blocked"
```

For A4H, use exactly the replay command above with the sealed A4F bundle path
instead of the fixture. The default runs every arm listed in the manifest, both
delays (0 and 3), and both worlds. `--arms P` restricts the replay explicitly.
For JXV this is the stream/bundle substrate only: a joint online predictor-policy
adapter must be supplied separately; this CLI must not be cited as joint forward.

`--retrieval off,on` expands off first, then the five online modes in caller
order, keeping covert separate in each decision record. Cases are selected before
any policy decision: first manifest history per task, length and truth stratum,
common then cheapest 1/2/3/none. Every selected failure stays in the output.
An absent stratum is not invented or called a pass. No held gate or first-failure
search is performed here.

## Frozen adapter: A4V-1

`bundle.json` has `version: A4V-1` and `artifacts` with exactly `manifest`,
`panel`, `checkpoint`. Each descriptor has relative `path` and exact file-byte
`sha256`; paths must resolve inside the bundle directory. The bundle itself is
pinned by `bundle.json.sha256`, or an externally held `--bundle-sha256` value.
These are integrity pins, not signatures or an independent admission seal.
All three artifacts are checked before parsing arrays or creating output; reads
use the verified in-memory bytes. All pins are checked again after replay. A
changed checkpoint, manifest, panel or bundle exits 2, not a new experiment.

`manifest.json` has:

- `version: A4V-1`, `synthetic: true` for planted examples;
- `seeds`: eligible policy seeds from 41–45;
- `arms`: any explicit subset of P, S, T, prompt-only, always, never, J1711,
  oracle (oracle is a separately labelled truth-fed reference);
- `histories`: ordered records `{row, task, history, length}`. Rows are exactly
  0 through N−1; `(task,history)` is unique; task is register or route.

`panel.npz` has exactly `scores` (FP32 winner one-hots `[N,2,4,8]`) and `truth`
(integer displayed slots `[N,2,4]`, range 0–7). These are frozen displays and
service/evaluator truth, not an online predictor interface. Manifest identity,
task, length, world and text never enter policy features.

`checkpoint.npz` has exactly four FP32 finite leaves for every learned arm/seed,
named `{seed}_{arm}_{i}` for i=0…3. Shapes are `(66,36)`, `(36,)`, `(12,5)`,
`(5,)`, the existing 2,477-scalar A4C tuple. Scripts have no leaves. A4F must
package its actual frozen leaves and display panel using this adapter and seal
the descriptors; no actual fit was available or opened for A4V.

## Stream and sinks

`a4b_caller.replay(..., on_event=...)` exposes opening, report and finish events
at their actual execution points. Values and states are immutable isolated
copies; even an observer re-enabling writes cannot mutate controller arrays.
Opening is `[N,2,...]`; report/finish compact requested episodes in
`np.nonzero(probe)` order. Learned events use corresponding GRU states. Script
events use displayed predictions, not fabricated recurrent states.

Every host text block, including refusals, has a matching `ExpressionStream`
submission. Forecast blocks use frozen prediction vectors; policy/report/finish
blocks use the corresponding snapshots; evaluator text uses the terminal
snapshot without feeding truth back. One FIFO worker copies snapshots and
renders deterministic 16×16 RGB tiles. No rendering, drain or renderer-dependent
decision happens on the text path. Consumer callbacks must themselves be fast.
The finite replay uses the existing unbounded snapshot queue; this is not a
bounded-memory live-service implementation.

Outputs:

- `text.jsonl`: ordered blocks, query/segment IDs, stage, composite key and latent
  SHA-256. Key contains bundle digest/task/history/length/arm/seed/mode/world/delay.
- `tiles.jsonl`: same IDs and keys, actual RGB pixels and `tile_digest`. The sink
  is written after drain, so it is a replay artifact, not a live transport.
- `decisions.json`: opening, probe, reply, finish, answer, credits, independent
  support/truth and prefix hash, with no removal of invalid or wrong decisions.
- `receipt.json`: counts, transcript/decision/ordered-tile digests, before/after
  artifact checks, sink path, first/last and p50/p95 text timing before drain.
  `text_*` timings are cumulative from replay start; `response_*` percentiles
  measure each episode from forecast emission to evaluation emission. Includes
  JIT, excludes drain; this is not a warmed inference benchmark.

`--renderer blocked` closes a renderer gate until all text/decisions have been
emitted, verifies that no tile escaped, then releases and drains. `off` disables
tiles as a test control, not a normal response mode. Off/on/blocked must have
identical transcript and decision digests; on/blocked must also have identical
ordered tile digests. Wall times may differ because CPU/thread scheduling is
shared; no equality of runtime is claimed.

FB-2 was not merged at the worker's base (12977f5); its own module calls itself
fixture-only, not a response adapter. No branch was merged or copied. This build
uses the existing production `expression.py` FIFO directly.

## Verified synthetic receipt

Tests: 30 passing across replay/caller/policy/register-v0; another 19 passing
across live/control/query expression. Full CPU batch suite is left to the lead.
The full CLI matrix emitted 1,920 episodes and 7,248 blocks. On and blocked each
wrote 7,248 ordered RGB tiles; off wrote zero. Text and decision digests matched
across all three modes; on/blocked tile digests matched. A corrupted checkpoint
was refused with exit 2 before creating output. Dedicated tests also alter the
panel, manifest and bundle, verify actual RGB against independent caller
snapshots, swap report sources, and mutate observer copies without changing
decisions.

Blocked run: first text 0.0001371869984723162 s; last text
1.4729156920002424 s, all before gate release; response p50
0.0006110764998084051 s and p95 0.001066447000084736 s. These are one synthetic
run, not a statistical noninterference or capability claim.

The planted fixture uses random small recurrence and forced readout biases,
not optimization. Its route-labelled tables repeat the register-labelled toy
tables; they prove adapter/stream coverage only, never route transfer. Learned
arms can fail safety/accuracy here, intentionally. No training, GPU, release,
node closure, flagship change or superiority claim is made.
