# Round 190 · Dense teachers retrieve unfamiliar bindings

Both frozen Qwen3 checkpoints qualified for a causal test of retrieval. In the longer task each question followed fourteen new bindings. The 4B model solved all four questions in 63 of 64 groups and the 8B model solved 62. **No teacher computation has been transferred to Knot.**

| Teacher and split | Complete groups | Correct of two | Unrestricted top choice |
|---|---:|---:|---:|
| 4B Instruct 2507, development | 30/32 | 124/128 | 65/128 |
| 4B, short | 60/64 | 249/256 | 212/256 |
| 4B, long | 63/64 | 255/256 | 254/256 |
| 8B, development | 32/32 | 128/128 | 126/128 |
| 8B, short | 62/64 | 254/256 | 231/256 |
| 8B, long | 62/64 | 254/256 | 254/256 |

## What the test identifies

Each prompt lists keys and values, then repeats one key followed by a colon. A group asks about two adjacent keys, swaps their values and asks about both again. Input length, answer order and the set of tokens stay fixed within each swap pair. A label preference, key alone or fixed line cannot solve a whole group. An exact key lookup can.

We used the [same test and thresholds as the Mamba screen](mamba-cues.md). The evaluator compares the logits of two possible next tokens without showing the alternatives to the teacher. Strictly higher wins. There were no ties. The unrestricted column instead requires the correct token to win across the vocabulary. The difference matters, particularly on development for 4B. Neither column tests multi-token generation. Architecture, training history, model size and tokenization differ across donors. The longer split uses different examples, so the scores cannot establish a benefit from longer delays.

The screen establishes retrieval under one format. [Planning an exchange](exchange-outcomes.md) remains a separate failure. Each successful donor next needs a causal test that distinguishes a sequence of state changes from an equivalent one-step update. Even a positive causal result would leave open whether the operation survives transfer to a smaller, teacher-free model.

## Reproduce

Use the dense BF16 checkpoints Qwen3-4B-Instruct-2507 and Qwen3-8B and a SHA-256 manifest per model as in the [earlier paired screen](donor-screen.md#execution). Place the models under ROOT. The reader checks the safetensors set, pinned file digests, tokenizer configuration and Apache 2.0 metadata. In a separate new output directory per model, on one leased GPU, run

```bash
python -m experiments.dense_cues --model Qwen3-8B --root ROOT \
  --manifest Qwen3-8B.sha256 --output NEW_OUTPUT
```

Repeat for the other model. We ran serially on one CMP 170HX with JAX FP32 arithmetic at highest matmul precision. The native tokenizer must preserve exact prefixes, one-token answer boundaries and fixed positions. Each prompt starts independently. There are no chat templates or generation loops. The initial development prompt requires an exact repeat and unchanged logits with recording disabled. An independent forward implementation must agree within 0.00001 on all logits. The maximum absolute differences were 0.00000430 and zero respectively.

Development uses seed 944001 with uppercase keys and colors. An eligible teacher needs at least 24/32 complete groups and 90% correct individual choices. Held-out short and long use lowercase keys and nouns, four and twelve distractors, seeds 944002 and 944003. Each requires at least 48/64 complete groups and 90% individual choices. We recorded only the last two token positions across 37 residual boundaries on development, with layer depth separate from token position. Keep the resulting arrays private. An independent local replay checked returned hashes, group structure, unique input sequences, actual token assignments, swapped answers, scores and the split gates.
