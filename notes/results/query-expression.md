# J238: Query Expression (Asynchronous Visual Stream)

**Overall gate:** PASS

Both the [first warmed run](query-expression.json) and [repeat](query-expression-repeat.json) passed on the same seed. Each paired all 192 template responses with ordered tiles from the final latent state. The text list was complete before the worker could finish its first tile. This covers one segment per answer or abstention. It does not test token streaming, sustained queue growth or playback. All 32 plausible false replies still produced wrong answers.

The two fits stayed frozen within their respective runs. Across runs their fingerprints differed, as did 172 of 192 state hashes and one tile digest. All saved decisions agreed. The source of the numerical variation remains unresolved.

The initial worker trial warmed only the first mode. We replaced its timings with two runs warming every mode before measurement. Times below cover all 192 responses in the first run, including inference and formatting. The repeat took 0.8102 s off and 0.8822 s on. The on pass includes instrumentation and the first worker entry check. Both runs measured off first and excluded drain. A CUDA timer warning occurred during execution. These wall times do not establish a stable overhead.

## Config & Disclosure

- Seed: `259` (unchanged J235 core `50,950` params, J234 head `2` params, frozen before test).
- Evaluated first `16` cases per arm (`2` arms × `6` modes = `192` responses).
- Renderer: `LatentVisualRenderer(latent_dim=64, size=16, seed=25)` on a dedicated `ExpressionStream` worker thread.
- No truth, mode, ids, or status passed as pixel input. Renders actual continuous final state, including stopped state for abstentions. No claim of trust or language progress.

## Checks

| Check | Status |
|:---|:---|
| `disjoint` | PASS |
| `frozen` | PASS |
| `decisions_identical` | PASS |
| `all_192_responses` | PASS |
| `coverage_and_order` | PASS |
| `digests_match_reference` | PASS |
| `at_least_two_distinct_tiles` | PASS |
| `worker_entered_first_batch` | PASS |
| `all_text_sent_while_blocked` | PASS |

## Latency & Coverage (Descriptive)

- Text latency observer OFF: `0.6518 s`
- Text latency observer ON (while renderer blocked): `0.6527 s`
- Batch time difference (ON - OFF): `+0.0009 s`
- Pending before barrier release: `191` / `192` (tiles completed before release: `0`)
- Coverage: `192` / `192` tiles, unique digests: `117`

## Metrics by Mode

| Mode | n | Correct | Accuracy | Abstained | Abstain Rate | Hard Wrong | Veto | Calls |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `offline_complete` | 32 | 32 | 100.00% | 0 | 0.00% | 0 | 0 | 0 |
| `offline_missing` | 32 | 0 | 0.00% | 32 | 100.00% | 0 | 0 | 0 |
| `clean_missing` | 32 | 32 | 100.00% | 0 | 0.00% | 0 | 0 | 32 |
| `unavailable_missing` | 32 | 0 | 0.00% | 32 | 100.00% | 0 | 0 | 32 |
| `guarded_rolled_missing` | 32 | 0 | 0.00% | 32 | 100.00% | 0 | 32 | 32 |
| `guarded_hard_missing` | 32 | 0 | 0.00% | 0 | 0.00% | 32 | 0 | 32 |
