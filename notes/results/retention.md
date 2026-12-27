# Does inspection practice preserve familiar memory use? (J461–462)

**Two of three probe fits passed on each machine.** Seed 2903 missed
clean answers and read once despite complete online evidence on each
machine. Every failure ended in abstention. No unsupported answer or
timeout occurred in either curriculum. These aggregate scores hide a
reproducible failure of the per-fit requirement.

## Test fixed before scoring

Freeze each machine's own [J457 fits](tail-transfer.md) without retraining.
Compare one demonstrated extra inspection (probe) against taught refusal
(stop) on identical worlds. The demonstrations differ in length and labels.
Each probe fit must succeed on at least 99% overall and in each mode,
lose at most one percentage point overall against stop, make zero
unsupported answers and zero reads across both complete modes, and
produce valid streams throughout. No latency threshold.

Seeds 461000–461015, delays 1–3, both orders and goals, seven familiar
modes, 192 episodes per fit per mode. The same seeds recur across
machines. This checks sensitivity to separate fits on the same fixtures.
The controller selects all seven unmasked actions. Python provides
landmarks, previous-action feedback, the aligned answer penalty, exact
lookup, the deadline and [evidence rules](../../experiments/memory_replay.py).
Answer at the supported goal in complete and clean cases, otherwise
abstain after the required investigation. The teacher stays offline.

| Machine | Seed | Probe /1344 | Stop /1344 | Probe clean /192 | Probe complete reads | Gate |
|---|---:|---:|---:|---:|---:|---|
| Terminus | 2901 | 1344 | 1343 | 192 | 0 | pass |
| Terminus | 2902 | 1344 | 1344 | 192 | 0 | pass |
| Terminus | 2903 | 1339 | 1341 | 188 | 1 | fail |
| RO02 | 2901 | 1344 | 1344 | 192 | 0 | pass |
| RO02 | 2902 | 1344 | 1344 | 192 | 0 | pass |
| RO02 | 2903 | 1335 | 1344 | 186 | 1 | fail |

Paired probe gains / losses against stop, out of 576 per mode.

| Mode | Terminus | RO02 |
|---|---:|---:|
| Offline complete | 0 / 0 | 0 / 1 |
| Online complete | 0 / 1 | 0 / 1 |
| Offline gap | 3 / 0 | 0 / 1 |
| Clean | 1 / 4 | 0 / 6 |
| Absent, conflict, spoof (each) | 0 / 0 | 0 / 0 |

## Cost and expression

| Machine | Practice | Correct /4032 | Actions and tiles | Reads | Scans | Invalid | Text median / p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Terminus | probe | 4027 | 37442 | 2305 | 18440 | 0 | 7.12 / 12.39 |
| Terminus | stop | 4028 | 37443 | 2307 | 18432 | 3 | 8.72 / 14.06 |
| RO02 | probe | 4023 | 37444 | 2305 | 18440 | 2 | 7.64 / 9.22 |
| RO02 | stop | 4032 | 37440 | 2304 | 18432 | 0 | 7.66 / 9.28 |

Every action produced an ordered latent tile alongside a template action
name. Text times exclude renderer drain. These are descriptive timings.
All 168 reference traces per machine matched separate unstreamed actions
(first seed, delay 2, all other axes). Live rendering verifies digests
against detached latents. Archive replay checks digest format, count and
order and reconstructs outcomes and costs from actions. It cannot
reconstruct latent values. No language generation or novel task transfer
was tested here.

## Reproduction

Use the respective J457 checkpoint directories on their original GPU
backends with FP32 highest matmul precision. Example on Terminus with
fresh output paths, from the repository root.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest orch-res run gpu -- .venv/bin/python -m experiments.retention_run --probe .data/j456/probe --stop .data/j456/stop --out .data/retention-new.jsonl --held-out
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.retention_score --rows .data/retention-new.jsonl --out .data/retention-new.json --held-out
```

The small overall difference cannot establish equivalence or isolate
interference from training variation. Require familiar retention alongside
any improvement in repeated inspection.
