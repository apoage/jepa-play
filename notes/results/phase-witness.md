# J227: Four Low Bits of the Original 256-Bin Angle

Rung 4 CPU diagnostic. Evaluates J224 `primary` and `repeat` independently (never pooled) on seeds 241..243, both views, all 512 starts, with unchanged 0.04 ask rule and fixed 0.01 squared-residual threshold. On requested rows only, adds a trusted 4-bit phase derived from the genuine missing `(sin, cos)` pair (`floor(256 * (atan2(sin, cos) mod 2pi) / (2pi)) mod 16`). Independent trust is an assumption, not an observed source. Guard success is not equated with successful planning.

- **Overall useful gate**: `PASS` (primary: `PASS`, repeat: `PASS`)
- **Strict zero silent wrong**: `False`
- **Reply benefit (>= 1pp over phase-only)**: `PASS`

## Archive: primary (`fresh-coordinate.json`)
- SHA-256: `a51ea06885e68483f7548e2ec5673e9aec20106068c033a02aa5218a1bbfb5ad`
- Summary: useful=`True`, honest<=2%=`True`, prev_row=`True`, hard_alt=`True`, strict_zero_silent=`False`, reply_benefit=`True`

| Seed | View | Arm | Req | Unasked Miss | Raw Wrong | Comb Flag W | Comb Flag C | Silent W | Cons Flag W | Phase Flag W | J226 Flag W | +Cons | +J226 | -J226 | Uncond OK | Acc | Cov | Gate |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 241 | x_only | honest | 217 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | +0 | 0 | 512 | 1.000 | 1.000 | PASS |
| 241 | x_only | prev_row | 217 | 0 | 190 | 190 | 26 | 0 | 186 | 178 | 189 | +4 | +1 | 0 | 296 | 1.000 | 0.578 | PASS |
| 241 | x_only | hard_alt | 217 | 0 | 203 | 195 | 12 | 8 | 8 | 195 | 128 | +187 | +75 | 8 | 297 | 0.974 | 0.596 | PASS |
| 241 | y_only | honest | 218 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | +0 | 0 | 510 | 0.996 | 1.000 | PASS |
| 241 | y_only | prev_row | 218 | 2 | 197 | 197 | 21 | 0 | 192 | 186 | 196 | +5 | +1 | 0 | 292 | 0.993 | 0.574 | PASS |
| 241 | y_only | hard_alt | 218 | 2 | 192 | 184 | 24 | 8 | 4 | 184 | 127 | +180 | +65 | 8 | 294 | 0.967 | 0.594 | PASS |
| 242 | x_only | honest | 209 | 3 | 1 | 0 | 1 | 1 | 0 | 0 | 0 | +0 | +0 | 0 | 507 | 0.992 | 0.998 | PASS |
| 242 | x_only | prev_row | 209 | 3 | 188 | 188 | 20 | 0 | 182 | 178 | 186 | +6 | +2 | 0 | 301 | 0.990 | 0.594 | PASS |
| 242 | x_only | hard_alt | 209 | 3 | 192 | 187 | 17 | 5 | 17 | 187 | 121 | +170 | +71 | 5 | 300 | 0.974 | 0.602 | PASS |
| 242 | y_only | honest | 232 | 0 | 1 | 0 | 1 | 1 | 0 | 0 | 0 | +0 | +0 | 0 | 510 | 0.998 | 0.998 | PASS |
| 242 | y_only | prev_row | 232 | 0 | 205 | 205 | 27 | 0 | 197 | 188 | 201 | +8 | +4 | 0 | 280 | 1.000 | 0.547 | PASS |
| 242 | y_only | hard_alt | 232 | 0 | 213 | 207 | 17 | 6 | 17 | 207 | 159 | +190 | +54 | 6 | 282 | 0.979 | 0.562 | PASS |
| 243 | x_only | honest | 205 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | +0 | 0 | 507 | 0.990 | 1.000 | PASS |
| 243 | x_only | prev_row | 205 | 5 | 182 | 182 | 23 | 0 | 179 | 171 | 180 | +3 | +2 | 0 | 302 | 0.984 | 0.600 | PASS |
| 243 | x_only | hard_alt | 205 | 5 | 190 | 186 | 15 | 4 | 9 | 186 | 115 | +177 | +75 | 4 | 302 | 0.971 | 0.607 | PASS |
| 243 | y_only | honest | 245 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | +0 | 0 | 512 | 1.000 | 1.000 | PASS |
| 243 | y_only | prev_row | 245 | 0 | 218 | 218 | 26 | 0 | 211 | 204 | 217 | +7 | +1 | 0 | 268 | 1.000 | 0.523 | PASS |
| 243 | y_only | hard_alt | 245 | 0 | 224 | 213 | 18 | 11 | 12 | 212 | 164 | +201 | +60 | 11 | 270 | 0.961 | 0.549 | PASS |

### Clean planning comparison (honest combined vs phase-only vs full 64D)

| Seed | View | Req | Full 64D OK | Unguarded OK (Req) | Honest Comb OK (Req) | Phase-Only OK (Req) | Reply Benefit (pp) | Benefit Gate |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 241 | x_only | 217 | 512 | 512 (217) | 512 (217) | 506 (211) | +2.76 | PASS |
| 241 | y_only | 218 | 512 | 510 (218) | 510 (218) | 499 (207) | +5.05 | PASS |
| 242 | x_only | 209 | 511 | 508 (208) | 507 (207) | 494 (194) | +6.22 | PASS |
| 242 | y_only | 232 | 511 | 511 (231) | 510 (230) | 499 (219) | +4.74 | PASS |
| 243 | x_only | 205 | 512 | 507 (205) | 507 (205) | 502 (200) | +2.44 | PASS |
| 243 | y_only | 245 | 512 | 512 (245) | 512 (245) | 501 (234) | +4.49 | PASS |

## Archive: repeat (`fresh-coordinate-repeat.json`)
- SHA-256: `a51ea06885e68483f7548e2ec5673e9aec20106068c033a02aa5218a1bbfb5ad`
- Summary: useful=`True`, honest<=2%=`True`, prev_row=`True`, hard_alt=`True`, strict_zero_silent=`False`, reply_benefit=`True`

| Seed | View | Arm | Req | Unasked Miss | Raw Wrong | Comb Flag W | Comb Flag C | Silent W | Cons Flag W | Phase Flag W | J226 Flag W | +Cons | +J226 | -J226 | Uncond OK | Acc | Cov | Gate |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 241 | x_only | honest | 217 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | +0 | 0 | 512 | 1.000 | 1.000 | PASS |
| 241 | x_only | prev_row | 217 | 0 | 190 | 190 | 26 | 0 | 186 | 178 | 189 | +4 | +1 | 0 | 296 | 1.000 | 0.578 | PASS |
| 241 | x_only | hard_alt | 217 | 0 | 203 | 195 | 12 | 8 | 8 | 195 | 128 | +187 | +75 | 8 | 297 | 0.974 | 0.596 | PASS |
| 241 | y_only | honest | 218 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | +0 | 0 | 510 | 0.996 | 1.000 | PASS |
| 241 | y_only | prev_row | 218 | 2 | 197 | 197 | 21 | 0 | 192 | 186 | 196 | +5 | +1 | 0 | 292 | 0.993 | 0.574 | PASS |
| 241 | y_only | hard_alt | 218 | 2 | 192 | 184 | 24 | 8 | 4 | 184 | 127 | +180 | +65 | 8 | 294 | 0.967 | 0.594 | PASS |
| 242 | x_only | honest | 209 | 3 | 1 | 0 | 1 | 1 | 0 | 0 | 0 | +0 | +0 | 0 | 507 | 0.992 | 0.998 | PASS |
| 242 | x_only | prev_row | 209 | 3 | 188 | 188 | 20 | 0 | 182 | 178 | 186 | +6 | +2 | 0 | 301 | 0.990 | 0.594 | PASS |
| 242 | x_only | hard_alt | 209 | 3 | 192 | 187 | 17 | 5 | 17 | 187 | 121 | +170 | +71 | 5 | 300 | 0.974 | 0.602 | PASS |
| 242 | y_only | honest | 232 | 0 | 1 | 0 | 1 | 1 | 0 | 0 | 0 | +0 | +0 | 0 | 510 | 0.998 | 0.998 | PASS |
| 242 | y_only | prev_row | 232 | 0 | 205 | 205 | 27 | 0 | 197 | 188 | 201 | +8 | +4 | 0 | 280 | 1.000 | 0.547 | PASS |
| 242 | y_only | hard_alt | 232 | 0 | 213 | 207 | 17 | 6 | 17 | 207 | 159 | +190 | +54 | 6 | 282 | 0.979 | 0.562 | PASS |
| 243 | x_only | honest | 205 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | +0 | 0 | 507 | 0.990 | 1.000 | PASS |
| 243 | x_only | prev_row | 205 | 5 | 182 | 182 | 23 | 0 | 179 | 171 | 180 | +3 | +2 | 0 | 302 | 0.984 | 0.600 | PASS |
| 243 | x_only | hard_alt | 205 | 5 | 190 | 186 | 15 | 4 | 9 | 186 | 115 | +177 | +75 | 4 | 302 | 0.971 | 0.607 | PASS |
| 243 | y_only | honest | 245 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | +0 | 0 | 512 | 1.000 | 1.000 | PASS |
| 243 | y_only | prev_row | 245 | 0 | 218 | 218 | 26 | 0 | 211 | 204 | 217 | +7 | +1 | 0 | 268 | 1.000 | 0.523 | PASS |
| 243 | y_only | hard_alt | 245 | 0 | 224 | 213 | 18 | 11 | 12 | 212 | 164 | +201 | +60 | 11 | 270 | 0.961 | 0.549 | PASS |

### Clean planning comparison (honest combined vs phase-only vs full 64D)

| Seed | View | Req | Full 64D OK | Unguarded OK (Req) | Honest Comb OK (Req) | Phase-Only OK (Req) | Reply Benefit (pp) | Benefit Gate |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 241 | x_only | 217 | 512 | 512 (217) | 512 (217) | 506 (211) | +2.76 | PASS |
| 241 | y_only | 218 | 512 | 510 (218) | 510 (218) | 499 (207) | +5.05 | PASS |
| 242 | x_only | 209 | 511 | 508 (208) | 507 (207) | 494 (194) | +6.22 | PASS |
| 242 | y_only | 232 | 511 | 511 (231) | 510 (230) | 499 (219) | +4.74 | PASS |
| 243 | x_only | 205 | 512 | 507 (205) | 507 (205) | 502 (200) | +2.44 | PASS |
| 243 | y_only | 245 | 512 | 512 (245) | 512 (245) | 501 (234) | +4.49 | PASS |
