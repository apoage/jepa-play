# J158-goal-ids

Tests whether opaque integer identity (without destination spellings in the
external goal adapter) suffices to match full J156 live behavior under the
unchanged live policy, factual table, veto, and J139 guard.

## Results

- Result: **PASS**
- Vocabulary size: **129**
- Goal map keys: **166**
- Dual presence keys: **332**
- Full vs J157 mismatches: **0** / 330
- Full vs ID-158 row/trace mismatches: **0** / **0**
- Full vs ID-159 row/trace mismatches: **0** / **0**
- ID-158 returns: **220** opaque, **220** matched inverse, **860** misses
- ID-159 returns: **220** opaque, **220** matched inverse, **860** misses
- Full arm score: **130** correct, **200** abstain, **0** wrong, **0** wrong facts
- ID-158 arm score: **130** correct, **200** abstain, **0** wrong, **0** wrong facts
- ID-159 arm score: **130** correct, **200** abstain, **0** wrong, **0** wrong facts
- Inverted controls (seed 158): **292** eligible, **292** conflicts flagged, **292** abstain, **0** wrong, **0** wrong facts
- Visuals complete: **True**
- One membership check per probe: **True**
- JSON report size: **178004** bytes (limit 800000)

## Disclosures

- Fixed development suite only (J91 seeds 23/25/31, shuffle 96, 330 J107 requests); no tuning, no training, no network access.
- Trusted local store assumed. External names matching gid followed by digits are reserved and rejected.
- Source vocabulary and factual names remain in the live policy and factual table.
- Local lookups are unchanged.
- No compression or latency claim is made.
