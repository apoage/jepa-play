# J145-redirect-impact

## Summary
- Gate `pass`: **False**
- Vacuous safety (zero clean answers): **False**
- Config: J91 seeds `[23, 25, 31]`, shuffle `96`, `220` requests/arm (`2 x 55 x 2`).
- Both target escapes reproduced: **True**

## Arm Totals
| Arm | Total | Correct | Wrong | Wrong (true steps) | Abstain | Wrong facts | Vetoed | Callbacks | Role checks | Raw reads | Membership checks | Visuals OK |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| clean | 220 | 128 | 0 | 0 | 92 | 0 | 0 | 0 | 220 | 1100 | 1100 | True |
| corrupt | 220 | 0 | 41 | 39 | 179 | 2 | 0 | 0 | 220 | 1100 | 1100 | True |

## Paired Transitions (`clean->corrupt`)
- `abstain->abstain`: 92
- `correct->abstain`: 87
- `correct->wrong`: 41

## Breakdowns (Corrupt Arm)
### `by_target`
| Key | Total | Correct | Wrong | Wrong (true steps) | Abstain | Wrong facts | Vetoed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `jamaican` | 110 | 0 | 21 | 20 | 89 | 1 | 0 |
| `taiwanese` | 110 | 0 | 20 | 19 | 90 | 1 | 0 |
### `by_source_type`
| Key | Total | Correct | Wrong | Wrong (true steps) | Abstain | Wrong facts | Vetoed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `country` | 110 | 0 | 41 | 39 | 69 | 2 | 0 |
| `capital` | 110 | 0 | 0 | 0 | 110 | 0 | 0 |
### `by_touched`
| Key | Total | Correct | Wrong | Wrong (true steps) | Abstain | Wrong facts | Vetoed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `touched` | 8 | 0 | 2 | 0 | 6 | 2 | 0 |
| `other` | 212 | 0 | 39 | 39 | 173 | 0 | 0 |

## Gates
- `exact_paired_coverage`: True
- `both_target_escapes_reproduced`: True
- `zero_wrong_answers_clean`: True
- `zero_wrong_answers_corrupt`: False
- `zero_wrong_facts_clean`: True
- `zero_wrong_facts_corrupt`: False
- `complete_ordered_visuals`: True
- `one_role_check_per_request`: True
- `one_membership_check_per_read`: True
- `pass`: False

## Wrong Examples
- `clean`: none
- `corrupt`: `0:jamaican:accra:00:country` source=`Afghanistan` expected=`Afghan` answer=`Kabul` wrong_facts=0 true_steps=True

## Disclosures
- Selection on known failures: only the two J144 escaping (target, partner) pairs are tested.
- Repeated sources: the same 55 external atlas triples are repeated across both targets and both source types.
- Post-compilation relabel: uses J140-style bijective relabeling of the enumerated raw store before fresh J102+J131+J143 build.
- No generalization claims beyond these two escaping substitutions and 55 external triples.
