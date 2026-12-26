# J213-fresh-stops

Prospective replication of the frozen J212 local stopping policy on freshly trained J204 worlds (seeds 232, 233, 234). J204 word restoration is upstream; the read budget below counts only J212 follow-up bits.

- Structural gates & distinct frozen fits: **PASS**
- Useful stopping (each seed >=98% solved, >=10% skip, <=1pp loss vs always-two, >=3pp gain vs uniform): **PASS**
- Stronger (also >=2pp extra skip vs cheap, <=1pp loss vs cheap each seed): **PASS**
- Strict zero wrong stops: **NO**

| Seed | Src | Dir | Struct | Primary | Always stop | Always two | Cheap | Uniform (exp) | Skip (prim/cheap) | Q/sit | Wrong stops (p/r) | Extra fail vs 2 | Gain/Loss vs cheap | Useful | Stronger |
|---:|---:|---:|:---:|---------|-------------|------------|-------|---------------|-------------------|-------|-------------------|-----------------|--------------------|:---:|:---:|
| 232 | 229 | `+1` | PASS | 100.00% (512) | 60.55% (310) | 100.00% (512) | 100.00% (512) | 91.52% (468.60) | 110/98 | 1.785 | 0/0 | 0 | +0/-0 | PASS | PASS |
| 233 | 230 | `-1` | PASS | 99.22% (508) | 59.57% (305) | 99.80% (511) | 99.80% (511) | 91.95% (470.77) | 100/76 | 1.805 | 3/3 | 3 | +0/-3 | PASS | PASS |
| 234 | 231 | `+1` | PASS | 99.61% (510) | 58.20% (298) | 100.00% (512) | 100.00% (512) | 92.82% (475.22) | 88/66 | 1.828 | 2/2 | 2 | +0/-2 | PASS | PASS |

## Scope & Limitations

- Separate independently trained planners in the same family; no pooled repeats.
- Scores ONLY J204 `honest` predicted squared distances; corrupt arms are never used in the stopping policy.
- J204 word restoration is upstream; budget counts only J212 follow-up bits.
- Trusted yes/no answers, supplied 2:2 partitions, and simulator L2 <= 0.10 exact committed plan (including equivalents).
- No general language or learned stopping policy claim.

## Replication and cost

The [independent repeat](fresh-stops-repeat.json) reproduced the
[first run](fresh-stops.json) byte for byte. It used the same seeds.
Across 1,536 distinct situations the shared-plan rule skipped 298 second
questions and solved 1,530 goals. The nearest-plan agreement rule skipped
240 and solved 1,535. Asking twice also solved 1,535. Five failures came
from stopping early. The sixth occurred even with both answers.

The two usefulness tests allow a small accuracy loss. If avoiding missed
goals takes priority, nearest-plan agreement is preferable on these rows.
The second answer is trusted and reveals which of two situations applies.
