# Round 178 · Static teacher embeddings for addressing

**Keep the MiniLM reference and retire this adapter.** Swapping in three frozen token tables preserved every exact-name command tape, but made useful synonym requests much less likely to reach the planner. The tables supplied only address vectors. The same [82-value reader](reference-reader.md), frozen exchange operators, decision heads and projected MiniLM planner inputs ran in every arm.

| Address source | 3 slots | 5 slots | 8 slots | 16 slots |
|---|---|---|---|---|
| MiniLM | 462, 462, 468 | 426, 426, 434 | 348, 348, 374 | 171, 171, 234 |
| Gemma 4 12B IT Q6_K | 308, 299, 309 | 193, 184, 199 | 97, 85, 104 | 5, 4, 7 |
| Gemma 4 12B IT QAT Q4_0 | 307, 298, 307 | 193, 184, 193 | 97, 85, 97 | 5, 4, 5 |
| EuroLLM 9B Instruct 2512 Q6_K | 6, 0, 7 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |

Counts are shortest plans with STOP per 512 valid synonym requests for fits 11–13. Each Gemma variant declined 505–508 valid requests at size 16 through UNKNOWN. EuroLLM triggered UNKNOWN on at least 486 requests in every cell and had two wrong stops across three-slot fits. All Gemma fits admitted one absent-object goal each at size five. EuroLLM admitted one each for fits 11 and 13 at size three. MiniLM admitted 2–68 absent-object goals per cell. Blanket rejection cannot demonstrate recognition of missing evidence.

All 48 cells failed the previous gate. No table achieved the additional ten percentage point improvement over MiniLM at sizes 8 and 16. Even a randomly initialized reader in seed 11 achieved 510 of 512 shortest size-16 plans for MiniLM and both Gemma variants. The other random fits scored zero. The shifted synonym control also produced wrong stops. An independent audit verified admission and gate counts. A separate [command replay](../../experiments/exchange_audit.py) checked legality on 163,433 accepted tapes, including repeated comparison arms, and agreed with every scored action count.

## What was extracted

For each locally verified GGUF, use the native vocabulary only. Prefix each of the 64 terms from `experiments.alias_inputs._flat_words()` with one space. Disable special token insertion and parsing. Decode the corresponding rows with [q6_table.read_rows](../../experiments/q6_table.py), average pieces in FP32, normalize and reshape to (32, 2, width). The selected rows agreed exactly with native dequantization. Both Gemma files use Q6_K for this tensor, with 64 single-token rows per file and zero identical normalized names across the two. Their comparison cannot isolate precision. EuroLLM used 89 distinct rows, all terms were multi-piece and 18 of 32 pairs shared at least one piece.

Use the [round 176](reference-reader.md) artifacts. Call `experiments.reference_eval.evaluate(inputs, fits, heads, readers, out, dev, address_bank=bank, seed_base=905500)` with pathlib paths under JAX FP32 highest, first with development enabled and then with a fresh output directory for the primary test. Use None for the MiniLM bank. Missing goals use 905800 + slot count. All fits share bindings and use the same 32 meanings as before. No transformer was executed. This evaluates compatibility with a frozen reader, leaving donor competence, causal operations and improvements to a standalone learner untested.
