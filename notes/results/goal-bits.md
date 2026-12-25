# J157-goal-bits

Tests whether external goal probes require destination strings by replacing only
`goal_lookup_raw` with a membership-only `BitGoalAdapter` (returning `"present"` on
hit and `None` on miss) while keeping the factual table, presence checks, veto, and
live policy unchanged.

## Results

- Result: **FAIL**
- Goal bit keys derived from snapshot: **166**
- Full vs J156 mismatches: **0** / 330
- Full vs bit row mismatches: **179** / 330
- Full vs bit trace mismatches: **220** / 330
- Bit arm probes: **294** hits, **1168** misses, **0** external goal destination reads
- Full arm score: **130** correct, **200** abstain, **0** wrong, **0** wrong facts
- Bit arm score: **0** correct, **330** abstain, **0** wrong, **0** wrong facts
- Inverted controls: **292** eligible, **292** conflicts flagged, **292** abstain, **0** wrong, **0** wrong facts
- Visuals complete: **True**
- One membership check per probe: **True**
- JSON report size: **225169** bytes (limit 800000)

## Disclosures

- Fixed development suite only (J91 seeds 23/25/31, shuffle 96, 330 J107 requests); no tuning, no training, no network access.
- Trusted local store assumed.
- Independent factual destination reads remain enabled for factual support checks.
- Local lookups are unchanged.
- No storage or latency claim is made.
