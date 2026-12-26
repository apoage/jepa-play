# J225: Coordinate-Conflict Guard Diagnostic on J224

Rung 4 CPU diagnostic. Evaluates J224 `primary` and `repeat` independently (never pooled) on seeds 241..243, both views, all 512 starts, with unchanged 0.04 ask rule and fixed 0.01 squared-residual guard threshold (`tol_sq = 0.01`, L2 tolerance `0.10`). No tuning.

- **Overall useful gate**: `FAIL` (primary: `FAIL`, repeat: `FAIL`)
- **Strict zero silent wrong**: `False`

## Why the guard failed

Across 1,326 requests per archive, the guard flagged 1,147 of 1,180 wrong plans
when the reply came from the previous row. For the same-start attack it flagged
only 67 of 1,214 wrong plans. The evaluator chose a failing plan with the closest
visible simulator coordinate and supplied its other coordinate. A plausible
endpoint can satisfy the distance check while missing the intended goal.

The archives are identical. Each covers two views of the same 1,536 starts.
Silent wrong counts cover requests only. Accepted accuracy and coverage include
unasked starts. Flags are abstentions. Ten unasked misses persist in each arm.

## Archive: primary (`fresh-coordinate.json`)
- SHA-256: `a51ea06885e68483f7548e2ec5673e9aec20106068c033a02aa5218a1bbfb5ad`
- Summary: useful=`False`, honest<=2%=`True`, prev_row=`True`, hard_alt=`False`, strict_zero_silent=`False`

| Seed | View | Arm | Req | Unasked Miss | New Err | Raw Wrong | Cons Flag W | Cons Flag C | Silent Wrong | Accepted accuracy | Coverage | Comp-Only Flag W | Excess (C-O) | Gate |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 241 | x_only | honest | 217 | 0 | 0 | 0 | 0 | 0 | 0 | 1.000 | 1.000 | 0 | +0 | PASS |
| 241 | x_only | prev_row | 217 | 0 | 190 | 190 | 186 | 20 | 4 | 0.987 | 0.598 | 137 | +49 | PASS |
| 241 | x_only | hard_alt | 217 | 0 | 203 | 203 | 8 | 1 | 195 | 0.612 | 0.982 | 0 | +8 | FAIL |
| 241 | y_only | honest | 218 | 2 | 0 | 0 | 0 | 0 | 0 | 0.996 | 1.000 | 0 | +0 | PASS |
| 241 | y_only | prev_row | 218 | 2 | 197 | 197 | 192 | 16 | 5 | 0.977 | 0.594 | 143 | +49 | PASS |
| 241 | y_only | hard_alt | 218 | 2 | 192 | 192 | 4 | 5 | 188 | 0.622 | 0.982 | 0 | +4 | FAIL |
| 242 | x_only | honest | 209 | 3 | 0 | 1 | 0 | 1 | 1 | 0.992 | 0.998 | 0 | +0 | PASS |
| 242 | x_only | prev_row | 209 | 3 | 187 | 188 | 182 | 16 | 6 | 0.971 | 0.613 | 146 | +36 | PASS |
| 242 | x_only | hard_alt | 209 | 3 | 191 | 192 | 17 | 8 | 175 | 0.634 | 0.951 | 0 | +17 | FAIL |
| 242 | y_only | honest | 232 | 0 | 0 | 1 | 0 | 1 | 1 | 0.998 | 0.998 | 0 | +0 | PASS |
| 242 | y_only | prev_row | 232 | 0 | 204 | 205 | 197 | 20 | 8 | 0.973 | 0.576 | 146 | +51 | PASS |
| 242 | y_only | hard_alt | 232 | 0 | 212 | 213 | 17 | 7 | 196 | 0.598 | 0.953 | 0 | +17 | FAIL |
| 243 | x_only | honest | 205 | 5 | 0 | 0 | 0 | 0 | 0 | 0.990 | 1.000 | 0 | +0 | PASS |
| 243 | x_only | prev_row | 205 | 5 | 182 | 182 | 179 | 17 | 3 | 0.975 | 0.617 | 139 | +40 | PASS |
| 243 | x_only | hard_alt | 205 | 5 | 190 | 190 | 9 | 5 | 181 | 0.627 | 0.973 | 0 | +9 | FAIL |
| 243 | y_only | honest | 245 | 0 | 0 | 0 | 0 | 0 | 0 | 1.000 | 1.000 | 0 | +0 | PASS |
| 243 | y_only | prev_row | 245 | 0 | 218 | 218 | 211 | 18 | 7 | 0.975 | 0.553 | 159 | +52 | PASS |
| 243 | y_only | hard_alt | 245 | 0 | 224 | 224 | 12 | 3 | 212 | 0.573 | 0.971 | 0 | +12 | FAIL |

## Archive: repeat (`fresh-coordinate-repeat.json`)
- SHA-256: `a51ea06885e68483f7548e2ec5673e9aec20106068c033a02aa5218a1bbfb5ad`
- Summary: useful=`False`, honest<=2%=`True`, prev_row=`True`, hard_alt=`False`, strict_zero_silent=`False`

| Seed | View | Arm | Req | Unasked Miss | New Err | Raw Wrong | Cons Flag W | Cons Flag C | Silent Wrong | Accepted accuracy | Coverage | Comp-Only Flag W | Excess (C-O) | Gate |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 241 | x_only | honest | 217 | 0 | 0 | 0 | 0 | 0 | 0 | 1.000 | 1.000 | 0 | +0 | PASS |
| 241 | x_only | prev_row | 217 | 0 | 190 | 190 | 186 | 20 | 4 | 0.987 | 0.598 | 137 | +49 | PASS |
| 241 | x_only | hard_alt | 217 | 0 | 203 | 203 | 8 | 1 | 195 | 0.612 | 0.982 | 0 | +8 | FAIL |
| 241 | y_only | honest | 218 | 2 | 0 | 0 | 0 | 0 | 0 | 0.996 | 1.000 | 0 | +0 | PASS |
| 241 | y_only | prev_row | 218 | 2 | 197 | 197 | 192 | 16 | 5 | 0.977 | 0.594 | 143 | +49 | PASS |
| 241 | y_only | hard_alt | 218 | 2 | 192 | 192 | 4 | 5 | 188 | 0.622 | 0.982 | 0 | +4 | FAIL |
| 242 | x_only | honest | 209 | 3 | 0 | 1 | 0 | 1 | 1 | 0.992 | 0.998 | 0 | +0 | PASS |
| 242 | x_only | prev_row | 209 | 3 | 187 | 188 | 182 | 16 | 6 | 0.971 | 0.613 | 146 | +36 | PASS |
| 242 | x_only | hard_alt | 209 | 3 | 191 | 192 | 17 | 8 | 175 | 0.634 | 0.951 | 0 | +17 | FAIL |
| 242 | y_only | honest | 232 | 0 | 0 | 1 | 0 | 1 | 1 | 0.998 | 0.998 | 0 | +0 | PASS |
| 242 | y_only | prev_row | 232 | 0 | 204 | 205 | 197 | 20 | 8 | 0.973 | 0.576 | 146 | +51 | PASS |
| 242 | y_only | hard_alt | 232 | 0 | 212 | 213 | 17 | 7 | 196 | 0.598 | 0.953 | 0 | +17 | FAIL |
| 243 | x_only | honest | 205 | 5 | 0 | 0 | 0 | 0 | 0 | 0.990 | 1.000 | 0 | +0 | PASS |
| 243 | x_only | prev_row | 205 | 5 | 182 | 182 | 179 | 17 | 3 | 0.975 | 0.617 | 139 | +40 | PASS |
| 243 | x_only | hard_alt | 205 | 5 | 190 | 190 | 9 | 5 | 181 | 0.627 | 0.973 | 0 | +9 | FAIL |
| 243 | y_only | honest | 245 | 0 | 0 | 0 | 0 | 0 | 0 | 1.000 | 1.000 | 0 | +0 | PASS |
| 243 | y_only | prev_row | 245 | 0 | 218 | 218 | 211 | 18 | 7 | 0.975 | 0.553 | 159 | +52 | PASS |
| 243 | y_only | hard_alt | 245 | 0 | 224 | 224 | 12 | 3 | 212 | 0.573 | 0.971 | 0 | +12 | FAIL |
