# J203-selective-read

Overall: **PASS**

| Seed | Subset / Offset | Complete Acc | Router Acc | First-Blank Acc | Spread-Blank Acc | Restored Agree | Nuisance Agree | Reads (C/N/Off/OnP/OnA) | Gate |
|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| 226 | `dax,zup` (+1) | 1.0000 (512/512) | 1.0000 (512/512) | 0.5156 (264/512) | 1.0000 (512/512) | 512/512 | 512/512 | 0/0/0/512/512 | PASS |
| 227 | `kiv,wug` (-1) | 1.0000 (512/512) | 1.0000 (512/512) | 0.4805 (246/512) | 1.0000 (512/512) | 512/512 | 512/512 | 0/0/0/512/512 | PASS |
| 228 | `dax,pel` (+1) | 1.0000 (512/512) | 1.0000 (512/512) | 0.5156 (264/512) | 1.0000 (512/512) | 512/512 | 512/512 | 0/0/0/512/512 | PASS |

Disclosures: explicit `'?'` gaps, supplied marker schema, hardcoded routing policy, trusted one-token store, exhaustive 16-plan search. Structural routing only; no learned uncertainty, natural language, autonomous query learning, conflict handling, or robustness claims.

## Replication and limits

The [independent repeat](selective-read-repeat.json) reproduced the same
score file byte for byte. Across 1,536 distinct double-blank queries the
router and the largest-spread control each selected the relevant slot
1,536 times. Taking the first blank succeeded 774 times. The control
comparison covers key selection only. It leaves no observed advantage
for subset routing over embedding spread on this task.

The router requests the missing retained slot by a fixed rule. When the
store was disconnected it made zero reads and abstained on all double
blanks. With an empty store it made one unsuccessful read per query and
still abstained. With a trusted reply it restored all original plans,
leaving the irrelevant blank untouched. The test does not establish that
the planner independently recognizes when its own prediction is unreliable.

A separate CPU audit reconstructed all three split minima per seed and
matched the saved values. In 440, 444 and 433 queries respectively,
neither the start nor the goal coordinate-bin pair appeared among the
5,120 training frames. All were solved as part of the perfect full set.
