# DX: D3 exposure inventory (partial, quarantined)

DX | D3 | test | Can prior instances and complete groups be independently inventoried?

This is not a disjointness certificate. No launch based on this inventory alone. All five available transports, including all held rows, are conservatively treated as exposed irrespective of whether a donor generated them. Unseen copies and exact historical staged inputs remain unknown. No replies were generated or rescored under a new rule.

## Canonicalization and limitation

`notes/results/d3-exposure.json` contains SHA-256 keys derived from canonical JSON, not prompt IDs. `experiments/d3_exposure.py` defines them: chains use start and sorted directed edges; sums use the sorted full letter-value table and queried word. Chain family keys delete each one edge, preserving the start, catching single-edge rewirings; sum family keys use the full table, catching re-lettered words. Arms, split, prefixes and line ordering are ignored. Unknown prompt shapes raise, rather than silently pass. This does not detect every possible changed-input relation, e.g. two-edge rewiring or changes to a sum table; a true result from `disjoint()` is not sufficient for a launch, especially with incomplete provenance. D1P must also compare whole groups, including the base and every changed-input member, and explicitly establish the intended family relation and audit missing sources. Neither semantic novelty under relabeling nor all intermediate overlaps is proved.

Input files (relative to main checkout): `.data/M3/wt/.data/M3/d3-transport/eval.json` (v1), `.data/M3/wt/.data/M3/d3-transport-v2/eval.json`, `.data/M3/d3-transport-v2p2/eval.json` (earlier transport; conservatively included without asserting exact protocol provenance), `.data/M3/d3-transport-v21/eval.json`, `.data/M3/d3-transport-v22/eval.json`. Each file contains 6 dev and 12 held groups per domain, all three arms; these are transport counts, not generated counts. The JSON includes every row of each transport, not just generated rows, including smoke and all held prompts and reference answers. v2.1/v2.2 share problems with different chain prefixes (M3D:158–163); v1 and v2 differ in some drawn groups.

## Calls and exposure

- v1 Round 218: both donors generated all three dev arms, 24 items per domain and arm; no held donor replies reported. `.data/M3/diag-256/` contains additional development diagnostics. The first v2 smoke used 21 prompts per donor, before v2.1; the lead also saw correctness despite the format-only rule (M3D:52–64). Both are quarantined by all-transport inclusion, subject to provenance caveat above.
- v2.1 smoke and stopped development: M3D:149–152 records remote `g9-dev-20261231-231632/ckpt/dev21/`; not independently inspected here. Quarantine entire v2.1 transport.
- Invalid call D: `.data/ro02-project/g9-d3-20261231-232233/ckpt/d3/{smoke22-4b,smoke22-8b,dev22-4b,dev22-8b}.jsonl`; v2.1 prefixes with v2.2 code; dev 144 4B and 59 8B replies. `.data/ro02-g9-d3-20261231-232233/INVALID-v21-prompt-files/` labels the error and includes a fetched 4B journal copy. Excluded from score recount, not from exposure quarantine.
- Call E: `.data/ro02-project/g9-d3-20261231-235843/ckpt/d3/` smoke journals only, 24 per donor; helper syntax error prevented dev. Call F: `.data/ro02-project/g9-all-20270101-001317/ckpt/d3/` smoke 24 per donor, dev 144 per donor and held 288 for 4B. 8B held ungenerated per M3D:283–300, not independently established across all storage.
- Held expected answers are in v2.2 `eval.json`; `prompts-held.json` and `prompts.json` include supplied-arm references. Held replies appear in call F `held22-4b.jsonl`, `.data/M3/f-fetch/held22-4b-replies.json`, and `.data/M3/sample-d3-held-20270101-015913/raw-4b-replies.json`; that sample directory also contains `sample.json`, `raw-4b-scores.json`, `counts.json` with sample answers/scores or counts. Other transport eval/prompt copies listed above also contain held material. A held expected chain was printed before the run (M3D:189–194); stage copies and operator access are not exhaustively audited. R219-review:25–28 documents known exposure and blind-reading limits. This is a known-file list, not a claim that every copy has been found.

## Independent complete-group recount under frozen v2.2

Regraded each call F journal record against `.data/M3/d3-transport-v22/eval.json`, checked each verdict against `correct_items`, required every observed group to contain all its eval members, and recomputed all(group) independently. This uses the existing frozen v2.2 item grader, not an independent interpretation of the reply rule. Source 4B: call F `dev22-4b.jsonl` and `held22-4b.jsonl`, score `notes/results/d3-v22/final-4b.json`. Source 8B: call F `dev22-8b.jsonl`, score `notes/results/d3-v22/score22-8b.json`.

| Cell | free chains | free sums | supplied chains / sums | format chains / sums |
|---|---|---|---|---|
| 4B dev | 23/24, 5/6 groups | 24/24, 6/6 | 6/6, 5/6 | 5/6, 0/6 |
| 4B held | 45/48, 9/12 | 41/48, 8/12 | 12/12, 7/12 | 10/12, 0/12 |
| 8B dev | 21/24, 3/6 | 18/24, 2/6 | 6/6, 3/6 | 4/6, 0/6 |

Free-only gates: 4B development open; 4B held missed; 8B development missed. This agrees with `notes/results/d3-protocol-v2.md`; it does not resolve its known overshoot and sum-reading defects. The host supplied prompts, assistant prefixes and reference answers in the supplied arm; no student training or causal-use finding follows.

## Open before D1P

Audit actual staged inputs and remaining reply/answer copies, determine the v2.1 stopped run's actual prompts, reconcile any additional transports and generation records, and quarantine anything unknown. Establish and test a defensible family relation beyond the helper's one-edge/same-table boundary, run group-level disjointness for seed 877002 on dev and held and verify the inventory and receipt independently. No disjoint proof means no launch. Outside review is pending; this is not node closure.
