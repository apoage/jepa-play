# J155 guarded-demo

Integration demo exposing the verified J152 guarded live paths through a terminal CLI with offline default and asynchronous visual tiles. No new scored claims or benchmarks.

## Usage

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv/bin/python -m experiments.guarded_demo \
  SOURCE EXEMPLAR [--connected] [--data-root .data] [--plain]
```

## Local prerequisites

- Python environment with JAX (CPU), numpy, and repo dependencies installed.
- Offline mode (default): `.data/j91/navigator.npz` only. No evidence file, static vectors, or teacher is loaded.
- Connected mode (`--connected`): `.data/j91/navigator.npz`, `.data/checked-evidence.json`, and the static name vectors used by `menu_demo.load_connected_context`. No results, atlas, labels, gold, fixture inputs, or teacher are read at runtime.

## Behavior

- **Offline (default)**: delegates directly to `menu_demo.run_menu_demo` with `connected_ctx=None` and the frozen J91 bundle.
- **Connected (`--connected`)**: builds the runtime context once via `menu_demo.load_connected_context`, enumerates the current raw lookup from `checked-evidence.json` vocabulary only (`accepted_cap_pairs` and `accepted_adj_pairs`), and applies:
  1. J152 foreign pools (`foreign_pools.rebuild_context_with_foreign_pools`)
  2. J146 combined veto (`union_hubs.build_combined_vetoed_dest_keys`)
  3. J148 reciprocal quarantine (`fact_quarantine.quarantine_tombstone_table`) and live presence (`goal_presence.live_presence_keys`)
  4. J143 live role guard (`live_role_guard.run_live_role_guarded_demo`)
- Connected mode is cold and non-interactive (no clarification reply, matching J153).
- Visual tiles are rendered asynchronously through `ExpressionStream` with text flushed before visuals, preserving ordered segment IDs (`q=0 s=0`, `q=0 s=1`, ...), including abstentions. `--plain` renders ASCII luminance without ANSI escape codes.
- Frozen J91 configuration (seeds 23/25/31, shuffle 96) is unchanged; no refit, no hidden global mutation, and no global precision changes.

## Observations (development examples)

All five checks executed on CPU with `JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1` and `--plain`:

| Mode | Source | Exemplar | Output | Tiles |
|---|---|---|---|---|
| offline | Paris | German | `result: French` (2 steps: `op 3 on Paris -> France`, `op 1 on France -> French`) | `q=0 s=0`, `q=0 s=1` |
| offline | Kabul | Albanian | `unknown: no plan for Kabul toward Albanian` (`result: unknown`) | `q=0 s=0` |
| connected | Kabul | Albanian | `result: Afghan` (2 steps: `op 3 on Kabul -> Afghanistan`, `op 1 on Afghanistan -> Afghan`) | `q=0 s=0`, `q=0 s=1` |
| connected | Afghanistan | Tirana | `abstained: unverified goal role for Tirana` | `q=0 s=0` |
| connected | Tirana | Algeria | `I could not verify the evidence needed to answer this request.` (`result: unknown (evidence_withheld)`) | `q=0 s=0` |

## Limitations

- Fixed development set; this is an integration demo, not a benchmark or new evaluation claim.
- Connected mode enumerates only the vocabulary present in `checked-evidence.json` and runs with no interactive clarification reply.
- Abstentions on unverified goal roles or withheld evidence are conservative by design; no tuning or fallback to unguarded lookups is performed.
- No training, no teacher inference, and no network access are used.
