# J43 Plan Stream (Offline & Connected J42 as Text + Latent Tiles)

Bounded integration test pairing text segments for actual predicted steps (or abstention) with immutable 12D latent states rendered asynchronously via `ExpressionStream`.

## Config

- J42 seed: `62`, first `12` shuffled queries (offline then connected, `24` total responses)
- Renderer: `LatentVisualRenderer(latent_dim=12, size=48, seed=25)`
- Anonymous EM fit: `k=2`, `16` restarts, `30` rounds, min cluster `12` (fit once, no teacher)
- Verdict: **PASS**

## Summary

- Decisions/calls match J42 reference (24/24): `True`
- Decisions/calls match text-only control (24/24): `True`
- Offline lookup calls: `0` (expected 0)
- Connected lookup calls: `32`
- Total emitted segments: `48` (tiles rendered: `48`)
- FIFO order & contiguous indices: `True`
- All digests match independent sync rerender: `True`
- Routes represented: `['local_accept', 'local_preserved', 'offline_abstain', 'retrieved_abstain', 'retrieved_accept']`

## Descriptive Timing (Warmed, No Speed Gate)
Both modes warm up on all 12 queries. The single measured pair runs text-only first and cannot establish a speed advantage.

- Stream text completion: `213.723` ms
- Stream drain (after all responses): `0.234` ms
- Stream total: `213.957` ms
- Text-only control total: `200.714` ms

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.plan_stream --demo-dir .data/plan-stream
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_plan_stream.py
```

Open `.data/plan-stream/index.html` to compare each pair. Add `--show-text` to print live segments. Terminal output adds I/O time to the stream run.

## Limitations

- Synthetic J42 linear-operator task with fixed length-3 grammar and known `k=2` local maps.
- Template text segments (no natural-language decoder or TTS playback sync yet).
- Unbounded FIFO queue in `ExpressionStream`; this demo retains states and is intended for short batches.
- Static HTML gallery is written only under ignored `.data/` when `--demo-dir` is passed.
