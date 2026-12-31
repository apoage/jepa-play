# Round 195 · Single-link recall did not qualify either donor for composition

We asked two frozen teachers to follow exactly two links and give the final word without generating an intermediate answer. Both failed the development gate. **No held-out prompts were scored.** We are parking single-pass extraction from these donors on this task. A prompted scratchpad, instruction tuning and other tasks remain open questions.

| Teacher | All eight right / 16 | Correct of two choices / 128 | Unrestricted top one / 128 |
|---|---:|---:|---:|
| Qwen3 4B Instruct 2507 | 2 | 86 | 69 |
| Qwen3 8B | 0 | 82 | 40 |

The same two teachers passed [single-link recall](dense-cues.md). Here a group uses two possible starting symbols, both arrangements of their first destinations and both arrangements of the corresponding terminal words. Changing any one factor flips the required answer. Each table stays in its original row order. An algorithm that sees only one mapping and the query can answer at most half under the balanced design, provided no other channel reveals the hidden mapping. The evaluator’s exact join solves every group. Even a passing result would leave open sensitivity to the instruction and shortcuts tied to the small tables. A smaller reader with pre-parsed typed vectors has a different interface and cannot be ranked against these results.

**Review.** An outside reviewer received the two machine-readable development results without this interpretation. The counts above agree with that review and a local reconstruction from the recorded candidate scores. This checks the arithmetic for this instruction. It leaves multi-token competence open.

## Reproduce

Use the validated round 190 model layout and leased GPU. The fixed instruction, both mappings, starting symbol and answer prefix are the only text the model sees. No worked examples, chat wrapper, candidate list or intermediate generation. Both correct candidate continuations must tokenize to distinct single tokens while preserving the original prompt prefix. Strict candidate-score wins determine the gate. There were no ties. Both first-prompt maximum full-logit reference errors were zero and exact repeat checks passed.

```bash
python -m experiments.compose_screen --model Qwen3-8B --root ROOT \
  --manifest Qwen3-8B.sha256 --output NEW_OUTPUT
```

Use the same command with the 4B Instruct model identifier and matching manifest in another directory. Seed 978001 produces 16 development groups with three entries in each mapping, uppercase to lowercase to colors. Require at least 12 complete groups and 90% of all rows individually correct. A passing donor would face 32 groups per split, lowercase to uppercase to nouns, three or six entries, seeds 978002 and 978003, with the same percentage requirements. A separate local replay reconstructed the two mappings from actual token IDs, checked the full cube and repeated the grading. This negative result concerns one fixed instruction and single next-token scoring.
