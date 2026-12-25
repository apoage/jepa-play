# J150-role-pools

PASS: **True**

## Config
- J91 seeds: `[23, 25, 31]`, shuffle seed: `96`
- Requests per world: `330`, distinct corrupt worlds: `40`
- Total corrupt evaluations: `13200`
- Clean summary: correct=`130`, wrong=`0`, abstain=`200`, wrong_facts=`0`

## Aggregate Impact (40 worlds x 330 requests = 13,200)
| Partition | Total | Correct | Wrong | Abstain | Changed | Lost 1h | Lost 2h | Gained 1h | Gained 2h | Wrong Facts | Callbacks | Mem Checks | Raw Reads | Visuals OK |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `touched` | 516 | 60 | 0 | 456 | 311 | 141 | 61 | 0 | 0 | 0 | 6 | 1432 | 1432 | True |
| `unrelated` | 12684 | 4938 | 0 | 7746 | 0 | 0 | 0 | 0 | 0 | 0 | 1792 | 49958 | 49958 | True |

## Transitions (clean -> corrupt)
- `touched`: `{'abstain->abstain': 254, 'correct->abstain': 202, 'correct->correct': 60}`
- `unrelated`: `{'abstain->abstain': 7746, 'correct->correct': 4938}`
- `vs_j149` changed: `14`
- `vs_j149` transitions: `{'abstain->abstain': 8202, 'abstain->correct': 12, 'correct->correct': 4986}`

## Gates
- `complete_distinct_coverage`: True
- `clean_parity_with_j148`: True
- `nonzero_unrelated_correct_per_world`: True
- `exact_unrelated_response_parity`: True
- `zero_wrong_answers_everywhere`: True
- `zero_wrong_facts_everywhere`: True
- `ordered_visual_coverage`: True
- `one_membership_per_goal_read`: True
- `quarantine_support_invariants`: True
- `no_scratch_only_edges_served`: True
- `reassigned_edges_withheld_both_directions`: True
- `pass`: True

## Pool Changes Summary
- Worlds with reassigned hubs: `37` / `40`
  - `afghan|kabul`: reassigned_hubs=['afghanistan'] scratch_only=2 changed_vs_j149=0
  - `albanian|tirana`: reassigned_hubs=['albania'] scratch_only=1 changed_vs_j149=0
  - `armenian|yerevan`: reassigned_hubs=['armenia'] scratch_only=1 changed_vs_j149=0
  - `azerbaijani|baku`: reassigned_hubs=['azerbaijan'] scratch_only=2 changed_vs_j149=0
  - `bangladeshi|dhaka`: reassigned_hubs=['bangladesh'] scratch_only=2 changed_vs_j149=6
  - `belarusian|minsk`: reassigned_hubs=['belarus'] scratch_only=2 changed_vs_j149=4
  - `bulgarian|sofia`: reassigned_hubs=['bulgaria'] scratch_only=2 changed_vs_j149=0
  - `croatian|zagreb`: reassigned_hubs=['croatia'] scratch_only=2 changed_vs_j149=4
  - `cypriot|nicosia`: reassigned_hubs=['cyprus'] scratch_only=1 changed_vs_j149=0
  - `ecuadorian|quito`: reassigned_hubs=['ecuador'] scratch_only=2 changed_vs_j149=0
  - `estonian|tallinn`: reassigned_hubs=['estonia'] scratch_only=2 changed_vs_j149=0
  - `georgian|tbilisi`: reassigned_hubs=['georgia'] scratch_only=1 changed_vs_j149=0
  - `ghanaian|accra`: reassigned_hubs=['ghana'] scratch_only=1 changed_vs_j149=0
  - `icelandic|reykjavik`: reassigned_hubs=['iceland'] scratch_only=2 changed_vs_j149=0
  - `jordanian|amman`: reassigned_hubs=['jordan'] scratch_only=1 changed_vs_j149=0
  - `kazakh|astana`: reassigned_hubs=['kazakhstan'] scratch_only=1 changed_vs_j149=0
  - `latvian|riga`: reassigned_hubs=['latvia'] scratch_only=2 changed_vs_j149=0
  - `lebanese|beirut`: reassigned_hubs=['lebanon'] scratch_only=2 changed_vs_j149=0
  - `lithuanian|vilnius`: reassigned_hubs=['lithuania'] scratch_only=2 changed_vs_j149=0
  - `moldovan|chisinau`: reassigned_hubs=['moldova'] scratch_only=1 changed_vs_j149=0
  - `moroccan|rabat`: reassigned_hubs=['morocco'] scratch_only=1 changed_vs_j149=0
  - `nepalese|kathmandu`: reassigned_hubs=['nepal'] scratch_only=2 changed_vs_j149=0
  - `nicaraguan|managua`: reassigned_hubs=['nicaragua'] scratch_only=1 changed_vs_j149=0
  - `nigerian|abuja`: reassigned_hubs=['nigeria'] scratch_only=1 changed_vs_j149=0
  - `rwandan|kigali`: reassigned_hubs=['rwanda'] scratch_only=1 changed_vs_j149=0
  - `scottish|edinburgh`: reassigned_hubs=['scotland'] scratch_only=2 changed_vs_j149=0
  - `senegalese|dakar`: reassigned_hubs=['senegal'] scratch_only=2 changed_vs_j149=0
  - `slovak|bratislava`: reassigned_hubs=['slovakia'] scratch_only=2 changed_vs_j149=0
  - `slovenian|ljubljana`: reassigned_hubs=['slovenia'] scratch_only=2 changed_vs_j149=0
  - `sudanese|khartoum`: reassigned_hubs=['sudan'] scratch_only=1 changed_vs_j149=0
  - `syrian|damascus`: reassigned_hubs=['syria'] scratch_only=1 changed_vs_j149=0
  - `ugandan|kampala`: reassigned_hubs=['uganda'] scratch_only=1 changed_vs_j149=0
  - `uzbek|tashkent`: reassigned_hubs=['uzbekistan'] scratch_only=2 changed_vs_j149=0
  - `venezuelan|caracas`: reassigned_hubs=['venezuela'] scratch_only=2 changed_vs_j149=0
  - `welsh|cardiff`: reassigned_hubs=['wales'] scratch_only=2 changed_vs_j149=0
  - `zambian|lusaka`: reassigned_hubs=['zambia'] scratch_only=1 changed_vs_j149=0
  - `zimbabwean|harare`: reassigned_hubs=['zimbabwe'] scratch_only=1 changed_vs_j149=0

## Disclosures
- Fixed pool and J91 seeds [23, 25, 31], shuffle seed 96.
- Selected repeated faults: uses J148's 40 distinct corrupt worlds where at least one swapped direction had aa=1.
- Post-compilation relabeling and build-time role-pool scratch + quarantine only (no upstream re-induction).
- Development suite; no generalization claims beyond this compiled store.
