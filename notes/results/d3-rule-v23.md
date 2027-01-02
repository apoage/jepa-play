# D3 reply rule v2.3 (prospective, pending review)

D1C | D3 | build | Can the frozen ruler reject repeated answers while accepting a terminal chain period and a named path lead-in?

For chains strip one final period and at most one initial `Answer:`, `The chain is:` or `The path is:` (case insensitive, inline or on its own line). The latter comes from ZC-R-D1P:13, the period from line 12. This is a parser allowlist, not a change to the prompt bytes. Sum syntax stays strict on punctuation. For sums allow one running-totals summary and one answer (`Answer:`, `Final answer:` or `Result:`); each recap must match the full sequence, not merely its last number. A second answer, matching or not, is `extra` (ZC-R-D1P:9). A running-totals summary followed by an answer remains legal.

D1B | D3 | build | Can the ruler accept checked zero-start additions while rejecting extra totals and excluding recorded exposure?

The criterion is 16 of 17 historical lookup-then-total shapes accepted, index 20 rejected as `extra` (a complete list followed by an unlabelled repeated final total). This discloses the conflict with 17/17; it does not relax the rule. Test planted shapes only, not historical donor scores. No decision moves into weights.

An optional zero start must immediately precede a checked first addition from zero. It consumes no letter. D3R1H lines 42–43 have ordinal steps: check position, letter, lookup and running expression. Lines 72–73 identify the first value twice by label: treat the first as a lookup only when the immediately following first-step label and value agree. Labelled recaps must repeat the complete sequence. No historical rescore, overshoot recount or evidence of donor improvement.

## Exposure and staging

D1C re-froze only the grader source hash. The 4B receipt is [here](d3-v23/disjoint-review.json); [8B](d3-v23/Qwen3-8B/disjoint-review.json) needs its own because the freeze binds the donor. Stage only the matching file as `disjoint-review.json`. These are builder transcriptions of Gemini's inventory review, not independent signatures on the new freezes. Obtain independent confirmation before launch: the gate checks binding, not authorship. The evidence digest covers the original review; two machine paths in the embedded text are replaced with portable variables.

Rebuild `d3-v23/disjoint.json` to a new file with `python -B -m experiments.d3_exposure evidence --root "$JEPA_PLAY_MAIN" --output "$TMPDIR/disjoint.json"`. The 29 relative sources include DX, five local evals, prompt files, the pinned checksum manifest and six verified journals. All 470 journal entries match local (item_id, SHA256(prompt + prefix)) pairs. The union contains 432 positional labels and 1,944 prompt hashes. All 432 labels recur in the new seed: they identify slots, not problems. Reject a matching prompt hash regardless of ID, or any DX problem or family key regardless of formatting, split or arm. For the DX definitions see [inventory](d3-exposure-inventory.md). This does not rule out more distant relatives.

The journal names do not establish coverage of the stopped dev21 job. Unsaved historical stage inputs cannot be proved identical to any local copy. Quarantine the full v1, v2, v2p2, v21 and v22 transport families, including ungenerated members; unknown copies remain unverified. Evidence is not approval. No smoke before D1PR2. Stage the frozen evidence beside each freeze and require a separate independent `disjoint-review.json` with `freeze_sha256`, `disjoint_sha256`, `disjoint: true`, reviewer and evidence. This is a trusted receipt, not authentication. Keep eval on CPU, copy smoke and admission receipts and passed dev scores explicitly, retain registry and journal paths. The independent D2C decision remains procedural.
