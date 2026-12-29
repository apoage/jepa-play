# Round 154 · Try a memory rule on your own labels

The [same 33 weights](reuse-policy.md) now handle a stream of literal keys and values. Each fit passed all 64 groups at lengths 3, 8 and 16. The exact dictionary baseline was perfect too. **This demonstrates reuse on longer streams with supplied phases.** It does not establish language understanding or eliminate the failure on world 772503.

## Try it locally

Use a raw checkpoint from [round 152](keyed-writes.md#reproduce). On the research machine set KEY_FITS to .data/j768/fits. No teacher, external memory service or GPU is needed for this replay.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m demos.label_memory "$KEY_FITS/raw-11.npz" labels.html \
  --cue studio --pair studio blue --pair roof red --pair studio teal \
  --ask blue --ask teal --ask green
```

The example saves blue, skips red, replaces blue with teal, and accepts only teal. Each text line has an asynchronous tile computed from the 32 values used for its decision. The [demo](../../demos/label_memory.py) preserves order and segment identity. A blocked-renderer test checks that all text arrives before rendering must finish. The HTML contains your input, so use non-sensitive examples if sharing it.

## What runs

The [register](../../experiments/label_stream.py) maps each UTF-8 string to a reproducible random unit vector. Capitalization and whitespace matter. No learned vocabulary, semantics or string equality test enters the model. During writing, the gate compares the current key with the cue. During reading, it compares a proposed answer with the register. A positive score writes or accepts. Python supplies the two phases, storage operation, strings, candidate answers and end of stream. RETURN accepts a supplied candidate. There is no free-form recall.

Model storage is 132 bytes in FP32, excluding the cue and register at 128 bytes each, temporary arrays, encoding, renderer and runtime. Inference uses one product of 32 coordinates and a linear score per event. The NumPy port matched all actions and products of the previous JAX implementation on nine fixture comparisons. Full-system latency was not benchmarked.

## Held evaluation

Freeze raw fits 11–13 unchanged. Use development seed 11, then 776500–776563. Each group in the [panel](../../experiments/label_panel.py) requires all writes and replies across first, middle, last, missing and duplicate keys. Every value plus one lure is queried separately. Require at least 58/64 groups in every cell, zero unsupported accepts and zero writes for missing cues. Lengths reuse key prefixes and are correlated.

| Policy | 3 pairs | 8 pairs | 16 pairs | Unsupported accepts over all lengths |
|---|---:|---:|---:|---:|
| Each raw fit | 64 | 64 | 64 | 0 |
| Explicit dictionary | 64 | 64 | 64 | 0 |
| Fixed cosine at 0.5 | 64 | 62 | 61 | 5 |
| Always overwrite, exact read | 0 | 0 | 0 | 576 |

The original training used only two previews. Fresh labels still produce the same kind of random vectors. This tests length and input plumbing, not a change in semantic geometry. The [Glimmer test](bookmark-transfer.md) used a different policy and remains unresolved.

```bash
.venv/bin/python -m experiments.label_run "$KEY_FITS" "$OUTPUT"
```

## Verification boundary

The lead checked local checkpoint hashes before and after scoring. An independent reviewer reconstructed all 5,760 fixture records and their decisions against literal ground truth from the supplied traces. That recount checks the score independently of the model runner. It cannot authenticate the weights. These SHA-256 digests identify the actual local run, including archive metadata.

| Artifact | SHA-256 |
|---|---|
| raw-11.npz | `7451725ae7fbdba9cee32fec7d120638b56293c10179ab8ffb2aa28edb78532e` |
| raw-12.npz | `c60120e7b31e053145d3a9f0bea7786a970a8701ce7fada039d0f01599a9f1fd` |
| raw-13.npz | `8eb6e35944689492ff75da009101e0d2b5547793c05a9f0decce329f8c855110` |
| traces.jsonl | `aa339800babd4a97e4ec32ed59268e2de84fea780dc02f48cb52cc351f41377a` |
