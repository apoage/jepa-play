# J211-committed-plans

Across the 1,536 situations, the full-plan question solved 912 and the first-action question solved 840 with the same branch planner. Nearest-plan voting solved 900. The best possible choice using simulator outcomes solved 923 under these constraints. The repeat contains the same situations and adds no independent observations.

Retrospective CPU diagnostic removing the continuation oracle from J208-210.
Each question splits four possible situations into two pairs (one trusted bit).
Before receiving the reply, the planner commits to one exact four-action plan
(ID 0..15) per branch with no later continuation choice or feedback. Outcomes
are scored using the original J204 simulator squared distance of that exact plan
`<= 0.01` (including equivalent plans).

Within each branch, the planner chooses the plan maximizing predicted supported
count (`<= 0.01`), then minimizing sum of predicted squared distances, then
smallest plan ID. Primary picks the question maximizing total predicted count
(tie: earliest J208 order). Controls use the identical branch planner:
J208 first-action question (recomputed from predictions and matched to saved `q`),
fixed first question, exact uniform average of all three, and offline single plan.
Cheap chooses the question maximizing total majority votes for nearest-plan ID
per branch (tie: smallest question) and uses the same branch planner.
Oracle optimizes questions and committed plans using true distances.

Pass gate (each seed, each input): primary `>= 50%`, `>= +2 pp` over both
J208 first-action question and uniform, `>= +10 pp` over offline, and within
`3 pp` of committed oracle. Cheap comparison is descriptive only.

Overall pass: **PASS**
J208 report SHA-256: `54b129edd53dfec67139d51a21c00d159ce1036d2c712643d6850069bc0d8ba8`

## reply-check.json (`PASS`)

- SHA-256: `c4369dae9473e65ba9d89bfae7d06c9a6ab2818799dc5f26232656f2a0bcf430`
- J204 replay verified: `True`
- J208 replay verified: `True`

| Seed | Primary | J208 q | Fixed | Uniform | Offline | Cheap | Oracle | J208 1st-act (ctx) | Gate |
|------|---------|--------|-------|---------|---------|-------|--------|--------------------|------|
| 229 | 59.96% | 53.91% | 53.32% | 53.58% | 35.55% | 58.98% | 60.74% | 90.82% | PASS |
| 230 | 59.57% | 55.27% | 53.12% | 53.06% | 33.98% | 58.79% | 59.96% | 90.82% | PASS |
| 231 | 58.59% | 54.88% | 53.71% | 53.26% | 34.38% | 58.01% | 59.57% | 88.87% | PASS |

## reply-check-repeat.json (`PASS`)

- SHA-256: `c4369dae9473e65ba9d89bfae7d06c9a6ab2818799dc5f26232656f2a0bcf430`
- J204 replay verified: `True`
- J208 replay verified: `True`

| Seed | Primary | J208 q | Fixed | Uniform | Offline | Cheap | Oracle | J208 1st-act (ctx) | Gate |
|------|---------|--------|-------|---------|---------|-------|--------|--------------------|------|
| 229 | 59.96% | 53.91% | 53.32% | 53.58% | 35.55% | 58.98% | 60.74% | 90.82% | PASS |
| 230 | 59.57% | 55.27% | 53.12% | 53.06% | 33.98% | 58.79% | 59.96% | 90.82% | PASS |
| 231 | 58.59% | 54.88% | 53.71% | 53.26% | 34.38% | 58.01% | 59.57% | 88.87% | PASS |

## Scope & Limitations

- Frozen retrospective diagnostic on J204 `honest` predicted squared distances.
- Supplied 2:2 partitions only; no learned query generation or fresh worlds.
- Cheap (majority nearest-plan ID) comparison is descriptive only.
- J208 first-action viability is reported separately as context only.
