# Muse Glimmer 1.5 on RO02

## Teacher throughput

On 2026-12-24 the CMP 170HX (64 GiB, compute capability 8.0) ran
[Meta's text-only Q4_K file](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa).
We used the [pre-Blackwell GGUF recommendation](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/GETTING_STARTED.md)
with llama.cpp b3c4781, CUDA 12.4, flash attention, FP16 KV cache, all
layers on the GPU. The file passed SHA-256 verification before and after caching.

| llama-bench workload | Mean tokens/s | Standard deviation |
| --- | ---: | ---: |
| 512 prompt tokens | 1,643.25 | 8.22 |
| 2,048 prompt tokens | 1,615.86 | 0.78 |
| 128 generated tokens | 43.40 | 0.09 |

[Three repetitions per workload](glimmer-bench.json). These are separate
synthetic benchmark modes at depth zero. No reasoning quality, end-to-end
latency, DFlash, long contexts or simultaneous requests measured. The benchmark
has no supplied seed. This is a working baseline. Speed relative to other
formats remains untested.

## Direct access to the frozen token table

[Probe](../../tools/ro02_probe/probe.py) · [Per-country answers](glimmer-probe.json)

The CPU probe reads Q4_K rows of `token_embd.weight` by vocabulary ID,
dequantizes them and compares unit vectors by dot product. It does not execute
the transformer. There is no prompt, generated text or trained classifier.

Of 40 country/capital pairs, 38 had both names available as single tokens with
the same leading space marker. Brazil and Colombia were omitted. Using the 38
eligible capitals as candidates, the nearest capital to each country was
correct **38/38**. With fixed predictions, none of 10,000 random permutations
of labels did as well (seed 14, add-one p ≈ 0.0001). That tests association
within this handpicked set. Each country had only one of its cities on offer.

## What changes with competing answers?

[Exploratory follow-up](../../tools/ro02_probe/challenge.py) · [Ranks and scores](glimmer-challenge.json)

The restricted 38/38 repeated. When the alternative was another city from the
same country, only 21 pairs had all three tokens present. The capital won 16/21.
Shanghai, Toronto, Sydney, Istanbul and Surabaya scored higher than their
respective capitals. This is consistent with strong geographic association.
It does not establish that the lookup identifies the capital relation.

Searching all 202,048 vocabulary entries except each query ID yielded **0/38**
capitals at rank one, 7/38 in the first five, 11/38 in the first ten and
**37/38 in the first hundred**. Median rank was 17.5. Ties count against the
target. Alternate spellings and token boundaries compete. For example, the
nearest neighbor of the space-prefixed France token was plain France.

A useful next test is a small relation-specific scorer over frozen candidates.
Split by country and hold out the entire country during fitting. Ask for
different relations about the same entity. Compare to raw cosine, surface-form
filtering and frequency baselines. These results cover a small, selected
geography list only. They measure retrieval, not reasoning or an extracted graph.

## Reproduction

Read the RO02 rules in AGENTS.md first. Verify the GPU UUID with nvidia-smi.
Use fresh local results directories. The scripts pin the engine source and
the benchmark script checks the model digest. The probe reuses that cached file.

```bash
orch-ro02 jepa-play tools/ro02-glimmer -o "$PWD/.data/bench-run" -- "bash bench.sh ${GPU_UUID:?}"
orch-ro02 jepa-play tools/ro02_probe -o "$PWD/.data/probe-run" -- 'bash run.sh'
```

The benchmark compiles in disposable scratch. Only the weights remain cached
on RO02. No teacher weights or embedding vectors are included here.

[Follow-up with mixed answer types and disjoint countries](relations.md)
