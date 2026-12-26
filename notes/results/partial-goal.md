# J222-partial-goal: Partial Goal Recovery (`x_only` and `y_only`)

- **Main gate:** PASS
- **Stronger gate (within 10pp of full in every cell):** FAIL
- **Distinct final / averaged fingerprints:** `True` / `True`

## Protocol
- J204 continuous world generator and split checks (no store, teacher, word front end, or question selector).
- Seeds `[238, 239, 240]`, one J198 tail-averaged J185 `gain` fit per seed (`16832` params, `2000` Adam steps, lr `0.001`, batch `32`, average updates `1801..2000`).
- Test: `512` clean latent starts (`32` per hidden plan), full 64D simulator endpoint tolerance `L2 <= 0.1`.
- Partial view planner receives ONLY projected predicted endpoints `(512, 16, 2)` and observed goal pair `(512, 2)`; argmin float64 squared distance, tie smallest plan ID.
- Gates: full `>=95%`; each seed/view `>=60%` and `>=30pp` above `goal_roll`, `plan_roll`, and exact `uniform`. Stronger also requires within `10pp` of `full`.

## Per-Seed Results

| Seed | View | Method | Success | Hidden Top-1 | Gain/Loss vs Full | Mean Gap | Min Gap | Zero Gaps |
|---:|:---|:---|---:|---:|---:|---:|---:|---:|
| 238 | full | full | 511/512 (99.80%) | 507/512 (99.02%) | - | 0.127299 | 0.000064 | 0 |
| 238 | x_only | observed | 454/512 (88.67%) | 443/512 (86.52%) | +0/-57 | 0.062394 | 0.000004 | 0 |
| 238 | x_only | goal_roll | 34/512 (6.64%) | 30/512 (5.86%) | +0/-477 | 0.364948 | 0.000041 | 0 |
| 238 | x_only | plan_roll | 14/512 (2.73%) | 2/512 (0.39%) | +0/-497 | 0.062394 | 0.000004 | 0 |
| 238 | x_only | sim_ceiling | 512/512 (100.00%) | 512/512 (100.00%) | +1/-0 | 0.061523 | 0.000000 | 0 |
| 238 | x_only | uniform | (7.19%) | - | - | - | - | - |
| 238 | y_only | observed | 461/512 (90.04%) | 451/512 (88.09%) | +1/-51 | 0.033852 | 0.000008 | 0 |
| 238 | y_only | goal_roll | 40/512 (7.81%) | 37/512 (7.23%) | +0/-471 | 0.361818 | 0.000029 | 0 |
| 238 | y_only | plan_roll | 14/512 (2.73%) | 7/512 (1.37%) | +0/-497 | 0.033852 | 0.000008 | 0 |
| 238 | y_only | sim_ceiling | 512/512 (100.00%) | 512/512 (100.00%) | +1/-0 | 0.033578 | 0.000000 | 0 |
| 238 | y_only | uniform | (7.19%) | - | - | - | - | - |
| 239 | full | full | 511/512 (99.80%) | 504/512 (98.44%) | - | 0.128344 | 0.000019 | 0 |
| 239 | x_only | observed | 459/512 (89.65%) | 444/512 (86.72%) | +0/-52 | 0.064430 | 0.000003 | 0 |
| 239 | x_only | goal_roll | 31/512 (6.05%) | 31/512 (6.05%) | +0/-480 | 0.393174 | 0.000016 | 0 |
| 239 | x_only | plan_roll | 15/512 (2.93%) | 7/512 (1.37%) | +0/-496 | 0.064430 | 0.000003 | 0 |
| 239 | x_only | sim_ceiling | 512/512 (100.00%) | 512/512 (100.00%) | +1/-0 | 0.063734 | 0.000000 | 0 |
| 239 | x_only | uniform | (7.29%) | - | - | - | - | - |
| 239 | y_only | observed | 457/512 (89.26%) | 438/512 (85.55%) | +0/-54 | 0.034025 | 0.000002 | 0 |
| 239 | y_only | goal_roll | 30/512 (5.86%) | 29/512 (5.66%) | +0/-481 | 0.362475 | 0.000007 | 0 |
| 239 | y_only | plan_roll | 15/512 (2.93%) | 6/512 (1.17%) | +0/-496 | 0.034025 | 0.000002 | 0 |
| 239 | y_only | sim_ceiling | 512/512 (100.00%) | 512/512 (100.00%) | +1/-0 | 0.033811 | 0.000000 | 0 |
| 239 | y_only | uniform | (7.29%) | - | - | - | - | - |
| 240 | full | full | 512/512 (100.00%) | 500/512 (97.66%) | - | 0.119810 | 0.000263 | 0 |
| 240 | x_only | observed | 441/512 (86.13%) | 422/512 (82.42%) | +0/-71 | 0.059177 | 0.000003 | 0 |
| 240 | x_only | goal_roll | 27/512 (5.27%) | 26/512 (5.08%) | +0/-485 | 0.407443 | 0.000101 | 0 |
| 240 | x_only | plan_roll | 10/512 (1.95%) | 6/512 (1.17%) | +0/-502 | 0.059177 | 0.000003 | 0 |
| 240 | x_only | sim_ceiling | 512/512 (100.00%) | 512/512 (100.00%) | +0/-0 | 0.059518 | 0.000000 | 0 |
| 240 | x_only | uniform | (7.21%) | - | - | - | - | - |
| 240 | y_only | observed | 465/512 (90.82%) | 452/512 (88.28%) | +0/-47 | 0.029610 | 0.000004 | 0 |
| 240 | y_only | goal_roll | 25/512 (4.88%) | 25/512 (4.88%) | +0/-487 | 0.358028 | 0.000026 | 0 |
| 240 | y_only | plan_roll | 11/512 (2.15%) | 4/512 (0.78%) | +0/-501 | 0.029610 | 0.000004 | 0 |
| 240 | y_only | sim_ceiling | 512/512 (100.00%) | 512/512 (100.00%) | +0/-0 | 0.028981 | 0.000000 | 0 |
| 240 | y_only | uniform | (7.21%) | - | - | - | - | - |

## Gate Summary

- Seed 238: main=`True`, stronger=`False`, split=`True`, oracle=`512/512`, full>=95%=`True`
  - `x_only`: {'ge_60': True, 'beats_goal_roll_30pp': True, 'beats_plan_roll_30pp': True, 'beats_uniform_30pp': True, 'within_10pp_of_full': False}
  - `y_only`: {'ge_60': True, 'beats_goal_roll_30pp': True, 'beats_plan_roll_30pp': True, 'beats_uniform_30pp': True, 'within_10pp_of_full': True}
- Seed 239: main=`True`, stronger=`False`, split=`True`, oracle=`512/512`, full>=95%=`True`
  - `x_only`: {'ge_60': True, 'beats_goal_roll_30pp': True, 'beats_plan_roll_30pp': True, 'beats_uniform_30pp': True, 'within_10pp_of_full': False}
  - `y_only`: {'ge_60': True, 'beats_goal_roll_30pp': True, 'beats_plan_roll_30pp': True, 'beats_uniform_30pp': True, 'within_10pp_of_full': False}
- Seed 240: main=`True`, stronger=`False`, split=`True`, oracle=`512/512`, full>=95%=`True`
  - `x_only`: {'ge_60': True, 'beats_goal_roll_30pp': True, 'beats_plan_roll_30pp': True, 'beats_uniform_30pp': True, 'within_10pp_of_full': False}
  - `y_only`: {'ge_60': True, 'beats_goal_roll_30pp': True, 'beats_plan_roll_30pp': True, 'beats_uniform_30pp': True, 'within_10pp_of_full': True}

## Replication and limits

The [independent retraining](partial-goal-repeat.json) matched the first
report byte for byte. Both used the same 1,536 starts. The full goal led to
1,534 successes, x alone to 1,354 and y alone to 1,383. Each partial view
was scored against the original full goal. Four of six seed and view
combinations lost more than ten percentage points.

The predictor rolled out all 16 four-action strings from a complete start.
A supplied search chose the nearest prediction using a known projection.
This tests incomplete goals without a list of possible situations. The
planner still receives the action menu and a precise continuous measurement.
The simulator comparison uses true endpoints and is descriptive only.
