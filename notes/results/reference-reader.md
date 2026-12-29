# Round 176 · An address reader recovers some synonyms but accepts missing objects

An 82-value reader trained on synthetic observations selected a slot or UNKNOWN for each requested object. All 6,144 exact-label tapes matched the [unadapted planner](four-slots.md). Among ordinary synonym requests it eliminated wrong stops and timeouts by declining many goals. **Every condition admitted some requests for objects that were absent.** Keep the reader experimental.

| Slots | Direct shortest | Reader shortest | Declined valid requests | Missing with any UNKNOWN | Further duplicate vetoes | Missing admitted |
|---|---|---|---|---|---|---|
| 3 | 452, 462, 446 | 465, 465, 467 | 47, 47, 45 | 465, 484, 451 | 2, 0, 4 | 45, 28, 57 |
| 5 | 380, 399, 369 | 427, 427, 433 | 85, 85, 79 | 485, 494, 468 | 3, 1, 13 | 24, 17, 31 |
| 8 | 233, 297, 260 | 358, 357, 371 | 154, 154, 140 | 486, 492, 469 | 3, 0, 15 | 23, 20, 28 |
| 16 | 65, 135, 66 | 167, 168, 250 | 342, 342, 261 | 503, 508, 482 | 6, 2, 21 | 3, 2, 9 |

Each count is out of 512 per fit, in seed order 11–13. An UNKNOWN anywhere blocks the request. Correct localization at sixteen slots occurred in only 479, 488 and 454 missing requests. Python separately vetoes duplicates and maps accepted addresses back to canonical projected vectors. It never repairs addresses. Evaluation pads batches by repeating accepted examples. No rejected goal enters the planner. The extra layer raises active parameters to 4,517. It requires the cached 384-dimensional input representations and compares each query to each candidate and its strongest alternatives. The explicit masks for these alternatives scale cubically in the slot count.

The preregistered gate required exact tape retention, 80% shortest on synonym requests, zero wrong stops and timeouts there, a ten-point gain over direct projection at eight and sixteen slots, and 25 points over both shuffled and random readers. We required at least 99% missing refusals from UNKNOWN and zero missing admissions. Six of twelve cells reached 80% shortest. Only one met the UNKNOWN floor. None passed all criteria.

Untrained reader 11 already achieved 512, 512, 512 and 509 shortest plans across sizes. It admitted 118 to 337 missing goals per size. The other untrained readers scored zero shortest synonym plans. A fixed cosine threshold of 0.5 with the same duplicate veto admitted zero to eight missing requests and achieved 79–82 shortest plans at sixteen slots. Shuffled training also came within 39 successes of the trained reader in fit 11 at size three. Separate review verified integer gates, decisions and tape accounting. Neither this test nor the [previous screen](reference-words.md) demonstrates teacher operation transfer.

## Reproduce

Run `python -m experiments.reference_fit READERS --seed 11` under a GPU lease, repeating for 12 and 13. Synthetic seed 896000 supplies 512 four-object worlds. Queries have cosine uniformly in [0.35, 1] to the corresponding unit vector. Half the worlds in expectation replace one query with unrelated data. Use shuffled-row seed 897001, FP32 highest, Adam 0.003, batch 64 and 1,500 steps.

With the same MiniLM input file, operators and heads as round 175, run `python -m experiments.reference_eval INPUTS FITS HEADS READERS OUT` with `--dev` first in a separate directory. Use 11 for development and 897500 + N for fresh bindings of the same words. Each incomplete twin replaces one uniformly selected target with the synonym of an outside object using 897800 + N. A shifted control reassigns the synonyms before permutation. No teacher runs online.
