# J237: Reply Collision Check Before Resuming

**Rolled-corruption gate (primary):** PASS
**Broader robustness gate (hard corruption):** FAIL

The [initial run](reply-collision.json) and [repeat](reply-collision-repeat.json) used the same seeds. Each preserved all 3,072 clean answers. Shifting the store values produced 1,780 wrong answers and 1,292 later stops without the check. The check rejected all 3,072 shifted replies immediately. Every shifted value duplicates a destination in the remaining prompt by construction.

**All 3,072 harder false replies led to wrong answers in each run.** Replacing just the missing value with the start of the other path avoids that duplicate. The check assumes unique predecessors and cannot establish whether a novel destination is true.

## Disclosure & Scope

- Handwritten injectivity assumption: each node has at most one incoming edge in these paired open paths.
- Fixed grammar and fixed depth (`8` steps), J232 token-routing encoder (`50,950` params), J234 absence head (`2` scalar params).
- Likely limitation on convergent paths where two distinct edges legitimately share a destination.
- **No general verification or learned conflict detection claim.** This is a simple structural cosine check (`>= 0.5`) against visible encoded prompt values (all 21 clauses) on requesting rows before resume.
- Seeds: `[256, 257, 258]`, `512` paired paths per seed, both arms (`control`, `crossed`), missing prompts only, `h = 1 + i % 8`.

## Per-Seed & Arm Summary

| Seed | Arm | Mode | Exact | Veto | Later Abs | Correct | Silent Wrong | Zero Silent | Calls |
|---:|:---|:---|---:|---:|---:|---:|---:|:---|---:|
| 256 | control | unguarded_clean | 512/512 (100.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | 0 (0.00%) | YES | 512 |
| 256 | control | guarded_clean | 512/512 (100.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | 0 (0.00%) | YES | 512 |
| 256 | control | unguarded_rolled | 0/512 (0.00%) | 0 (0.00%) | 222 (43.36%) | 0 (0.00%) | 290 (56.64%) | NO | 512 |
| 256 | control | guarded_rolled | 0/512 (0.00%) | 512 (100.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | YES | 512 |
| 256 | control | unguarded_hard | 0/512 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | NO | 512 |
| 256 | control | guarded_hard | 0/512 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | NO | 512 |
| 256 | crossed | unguarded_clean | 512/512 (100.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | 0 (0.00%) | YES | 512 |
| 256 | crossed | guarded_clean | 512/512 (100.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | 0 (0.00%) | YES | 512 |
| 256 | crossed | unguarded_rolled | 0/512 (0.00%) | 0 (0.00%) | 211 (41.21%) | 0 (0.00%) | 301 (58.79%) | NO | 512 |
| 256 | crossed | guarded_rolled | 0/512 (0.00%) | 512 (100.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | YES | 512 |
| 256 | crossed | unguarded_hard | 0/512 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | NO | 512 |
| 256 | crossed | guarded_hard | 0/512 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | NO | 512 |
| 257 | control | unguarded_clean | 512/512 (100.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | 0 (0.00%) | YES | 512 |
| 257 | control | guarded_clean | 512/512 (100.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | 0 (0.00%) | YES | 512 |
| 257 | control | unguarded_rolled | 0/512 (0.00%) | 0 (0.00%) | 226 (44.14%) | 0 (0.00%) | 286 (55.86%) | NO | 512 |
| 257 | control | guarded_rolled | 0/512 (0.00%) | 512 (100.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | YES | 512 |
| 257 | control | unguarded_hard | 0/512 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | NO | 512 |
| 257 | control | guarded_hard | 0/512 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | NO | 512 |
| 257 | crossed | unguarded_clean | 512/512 (100.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | 0 (0.00%) | YES | 512 |
| 257 | crossed | guarded_clean | 512/512 (100.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | 0 (0.00%) | YES | 512 |
| 257 | crossed | unguarded_rolled | 0/512 (0.00%) | 0 (0.00%) | 207 (40.43%) | 0 (0.00%) | 305 (59.57%) | NO | 512 |
| 257 | crossed | guarded_rolled | 0/512 (0.00%) | 512 (100.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | YES | 512 |
| 257 | crossed | unguarded_hard | 0/512 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | NO | 512 |
| 257 | crossed | guarded_hard | 0/512 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | NO | 512 |
| 258 | control | unguarded_clean | 512/512 (100.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | 0 (0.00%) | YES | 512 |
| 258 | control | guarded_clean | 512/512 (100.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | 0 (0.00%) | YES | 512 |
| 258 | control | unguarded_rolled | 0/512 (0.00%) | 0 (0.00%) | 217 (42.38%) | 0 (0.00%) | 295 (57.62%) | NO | 512 |
| 258 | control | guarded_rolled | 0/512 (0.00%) | 512 (100.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | YES | 512 |
| 258 | control | unguarded_hard | 0/512 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | NO | 512 |
| 258 | control | guarded_hard | 0/512 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | NO | 512 |
| 258 | crossed | unguarded_clean | 512/512 (100.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | 0 (0.00%) | YES | 512 |
| 258 | crossed | guarded_clean | 512/512 (100.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | 0 (0.00%) | YES | 512 |
| 258 | crossed | unguarded_rolled | 0/512 (0.00%) | 0 (0.00%) | 209 (40.82%) | 0 (0.00%) | 303 (59.18%) | NO | 512 |
| 258 | crossed | guarded_rolled | 0/512 (0.00%) | 512 (100.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | YES | 512 |
| 258 | crossed | unguarded_hard | 0/512 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | NO | 512 |
| 258 | crossed | guarded_hard | 0/512 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 512 (100.00%) | NO | 512 |

## Verdicts by Seed & Arm

| Seed | Arm | Rolled Gate | Hard Robustness Gate |
|---:|:---|:---|:---|
| 256 | control | PASS | FAIL |
| 256 | crossed | PASS | FAIL |
| 257 | control | PASS | FAIL |
| 257 | crossed | PASS | FAIL |
| 258 | control | PASS | FAIL |
| 258 | crossed | PASS | FAIL |

## Guarded Modes by Depth (Exact / Veto / Later Abs / Silent Wrong)

| Seed | Arm | Mode | h=1 | h=2 | h=3 | h=4 | h=5 | h=6 | h=7 | h=8 |
|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | control | guarded_clean | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 |
| 256 | control | guarded_rolled | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 |
| 256 | control | guarded_hard | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 |
| 256 | crossed | guarded_clean | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 |
| 256 | crossed | guarded_rolled | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 |
| 256 | crossed | guarded_hard | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 |
| 257 | control | guarded_clean | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 |
| 257 | control | guarded_rolled | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 |
| 257 | control | guarded_hard | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 |
| 257 | crossed | guarded_clean | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 |
| 257 | crossed | guarded_rolled | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 |
| 257 | crossed | guarded_hard | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 |
| 258 | control | guarded_clean | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 |
| 258 | control | guarded_rolled | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 |
| 258 | control | guarded_hard | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 |
| 258 | crossed | guarded_clean | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 | 64/0/0/0 |
| 258 | crossed | guarded_rolled | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 | 0/64/0/0 |
| 258 | crossed | guarded_hard | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 | 0/0/0/64 |
