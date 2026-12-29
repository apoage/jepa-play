# Round 165 · Agreement between two reports

Neither dense Qwen3 teacher passed the [operation transfer screen](donor-protocol.md). A pair counts only if both answers are right when one source exchanges the properties assigned to two names. Each member has the same question and word multiset. The model sees each prompt alone. We did not search for operations or train a student from these answers.

| Local donor | Split | Correct / 128 | Invalid | Complete / 64 | Complete by depth / 32 |
|---|---|---:|---:|---:|---|
| 4B Instruct 2507 | Calibration | 91 | 15 | 30 | 16, 14 |
| 8B | Calibration | 99 | 0 | 38 | 18, 20 |
| 4B Instruct 2507 | Held | 94 | 0 | 32 | 18, 14 |
| 8B | Held | 83 | 0 | 25 | 14, 11 |

All four strata needed 90% complete pairs and a 20 percentage point margin over each fixed and calibration-selected single-token control. Controls achieved zero complete pairs. All margins passed, all absolute gates failed. The larger model led on calibration and trailed on held prompts. Model size, training and the assistant prefix differ, so this cannot isolate a size effect.

## Execution

The two local BF16 checkpoints ran separately on one CMP 170HX in JAX 0.11.0 with FP32 arithmetic at highest matmul precision. The native tokenizer used tokenizers 0.22.2, no automatic special tokens and one user message followed by an assistant prefix. The 8B prefix included its empty thinking block. We accepted only a literal single-token YES or NO from unrestricted greedy next-token selection, without retry. A format failure counts as wrong.

Use [donor_inputs](../../experiments/donor_inputs.py) v2 with calibration seed 804000 and held seed 804500. Before scoring, a shared lexical token in v1 led us to change one distractor verb from “sounded” to “rang”. The non-template lexical sets had 80 and 82 native token IDs including leading-space variants, without overlap. This check excludes template words and does not address pretraining contamination. The first split has one or two distractors and the second has three or four.

The same grader order would have allowed an ID lookup to predict **128/128** answers after calibration. Independent review caught this before the first score. We used the original shuffle 833 locally and separate anonymous transport permutations 848000 and 848500. Only prompt strings traveled to the model. The grading process checked prompt digests and order locally. All 512 outcomes were independently recounted.

## Reproduction boundary

Use the [local runner](../../experiments/qwen_decide.py) with an approved model directory, a SHA-256 manifest covering its tensor shards, index, config and tokenizer, and fresh JSON output. Generate the ordered JSON string list using `donor_transport.prompts(split)`. The items file maps calibration and eval, in that order, to objects containing an `items` array of sorted unique lexical items from `donor_inputs.build_v2_rows(split)`. Run each split and checkpoint in a fresh leased process and use `donor_transport.score(split, replies)` locally. Keep manifests and weight files private. Local licence files and cards indicate Apache 2.0. Upstream revisions are unverified.

An earlier attention contraction exceeded the 1e-5 tolerance against an independently written JAX formula by reaching maximum absolute logit errors of 3.15e-5 and 4.20e-5. Switching to explicit head-batched contractions produced exact agreement and repeatability for ascending IDs 1–64 and reversed IDs 32–1. Resuming at boundaries 1, 18 and 35 on the first input gave identical logits. We checked the first prompt of every run against the reference and reran it. The two formulas can share backend arithmetic. A tiny NumPy oracle supplies an additional check. Upstream runtime parity remains unverified.

A separate EuroLLM-9B-Instruct-2512 Q6_K feasibility check matched native decoding for 12 sampled blocks across four tensors. Its tokenizer still had lexical overlap, including on a second vocabulary design with leading spaces. No answers from that model were scored. No claim about precision or model era follows.
