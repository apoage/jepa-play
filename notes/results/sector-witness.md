# J226: Four Trusted Bits for Plausible Alternatives

Rung 4 CPU diagnostic. Evaluates J224 `primary` and `repeat` independently (never pooled) on seeds 241..243, both views, all 512 starts, with unchanged 0.04 ask rule and fixed 0.01 squared-residual threshold. On requested rows only, adds a trusted 4-bit sector derived from the genuine missing `(sin, cos)` pair. Independent trust is an assumption, not an observed source. Guard success is not equated with successful planning.

- **Overall useful gate**: `FAIL` (primary: `FAIL`, repeat: `FAIL`)
- **Strict zero silent wrong**: `False`
- **Reply benefit (>= 1pp over midpoint-only)**: `PASS`

## Archive: primary (`fresh-coordinate.json`)
- SHA-256: `a51ea06885e68483f7548e2ec5673e9aec20106068c033a02aa5218a1bbfb5ad`
- Summary: useful=`False`, honest<=2%=`True`, prev_row=`True`, hard_alt=`False`, strict_zero_silent=`False`, reply_benefit=`True`

| Seed | View | Arm | Req | Unasked Miss | Raw Wrong | Comb Flag W | Comb Flag C | Silent W | Cons Flag W | Sec Flag W | Added | Uncond OK | Acc | Cov | Gate |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 241 | x_only | honest | 217 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | 512 | 1.000 | 1.000 | PASS |
| 241 | x_only | prev_row | 217 | 0 | 190 | 189 | 21 | 1 | 186 | 185 | +3 | 301 | 0.997 | 0.590 | PASS |
| 241 | x_only | hard_alt | 217 | 0 | 203 | 128 | 1 | 75 | 8 | 122 | +120 | 308 | 0.804 | 0.748 | FAIL |
| 241 | y_only | honest | 218 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | 510 | 0.996 | 1.000 | PASS |
| 241 | y_only | prev_row | 218 | 2 | 197 | 196 | 17 | 1 | 192 | 196 | +4 | 296 | 0.990 | 0.584 | PASS |
| 241 | y_only | hard_alt | 218 | 2 | 192 | 127 | 10 | 65 | 4 | 126 | +123 | 308 | 0.821 | 0.732 | FAIL |
| 242 | x_only | honest | 209 | 3 | 1 | 0 | 1 | 1 | 0 | 0 | +0 | 507 | 0.992 | 0.998 | PASS |
| 242 | x_only | prev_row | 209 | 3 | 188 | 186 | 16 | 2 | 182 | 182 | +4 | 305 | 0.984 | 0.605 | PASS |
| 242 | x_only | hard_alt | 209 | 3 | 192 | 121 | 11 | 71 | 17 | 115 | +104 | 306 | 0.805 | 0.742 | FAIL |
| 242 | y_only | honest | 232 | 0 | 1 | 0 | 1 | 1 | 0 | 0 | +0 | 510 | 0.998 | 0.998 | PASS |
| 242 | y_only | prev_row | 232 | 0 | 205 | 201 | 21 | 4 | 197 | 199 | +4 | 286 | 0.986 | 0.566 | PASS |
| 242 | y_only | hard_alt | 232 | 0 | 213 | 159 | 8 | 54 | 17 | 153 | +142 | 291 | 0.843 | 0.674 | FAIL |
| 243 | x_only | honest | 205 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | 507 | 0.990 | 1.000 | PASS |
| 243 | x_only | prev_row | 205 | 5 | 182 | 180 | 17 | 2 | 179 | 178 | +1 | 308 | 0.978 | 0.615 | PASS |
| 243 | x_only | hard_alt | 205 | 5 | 190 | 115 | 7 | 75 | 9 | 112 | +106 | 310 | 0.795 | 0.762 | FAIL |
| 243 | y_only | honest | 245 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | 512 | 1.000 | 1.000 | PASS |
| 243 | y_only | prev_row | 245 | 0 | 218 | 217 | 21 | 1 | 211 | 215 | +6 | 273 | 0.996 | 0.535 | PASS |
| 243 | y_only | hard_alt | 245 | 0 | 224 | 164 | 6 | 60 | 12 | 159 | +152 | 282 | 0.825 | 0.668 | FAIL |

### Clean planning comparison (honest combined vs midpoint-only vs full)

| Seed | View | Req | Full 64D OK | Unguarded OK (Req) | Honest Comb OK (Req) | Midpoint OK (Req) | Reply Benefit (pp) | Benefit Gate |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 241 | x_only | 217 | 512 | 512 (217) | 512 (217) | 458 (163) | +24.88 | PASS |
| 241 | y_only | 218 | 512 | 510 (218) | 510 (218) | 457 (165) | +24.31 | PASS |
| 242 | x_only | 209 | 511 | 508 (208) | 507 (207) | 450 (150) | +27.27 | PASS |
| 242 | y_only | 232 | 511 | 511 (231) | 510 (230) | 466 (186) | +18.97 | PASS |
| 243 | x_only | 205 | 512 | 507 (205) | 507 (205) | 455 (153) | +25.37 | PASS |
| 243 | y_only | 245 | 512 | 512 (245) | 512 (245) | 462 (195) | +20.41 | PASS |

## Archive: repeat (`fresh-coordinate-repeat.json`)
- SHA-256: `a51ea06885e68483f7548e2ec5673e9aec20106068c033a02aa5218a1bbfb5ad`
- Summary: useful=`False`, honest<=2%=`True`, prev_row=`True`, hard_alt=`False`, strict_zero_silent=`False`, reply_benefit=`True`

| Seed | View | Arm | Req | Unasked Miss | Raw Wrong | Comb Flag W | Comb Flag C | Silent W | Cons Flag W | Sec Flag W | Added | Uncond OK | Acc | Cov | Gate |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 241 | x_only | honest | 217 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | 512 | 1.000 | 1.000 | PASS |
| 241 | x_only | prev_row | 217 | 0 | 190 | 189 | 21 | 1 | 186 | 185 | +3 | 301 | 0.997 | 0.590 | PASS |
| 241 | x_only | hard_alt | 217 | 0 | 203 | 128 | 1 | 75 | 8 | 122 | +120 | 308 | 0.804 | 0.748 | FAIL |
| 241 | y_only | honest | 218 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | 510 | 0.996 | 1.000 | PASS |
| 241 | y_only | prev_row | 218 | 2 | 197 | 196 | 17 | 1 | 192 | 196 | +4 | 296 | 0.990 | 0.584 | PASS |
| 241 | y_only | hard_alt | 218 | 2 | 192 | 127 | 10 | 65 | 4 | 126 | +123 | 308 | 0.821 | 0.732 | FAIL |
| 242 | x_only | honest | 209 | 3 | 1 | 0 | 1 | 1 | 0 | 0 | +0 | 507 | 0.992 | 0.998 | PASS |
| 242 | x_only | prev_row | 209 | 3 | 188 | 186 | 16 | 2 | 182 | 182 | +4 | 305 | 0.984 | 0.605 | PASS |
| 242 | x_only | hard_alt | 209 | 3 | 192 | 121 | 11 | 71 | 17 | 115 | +104 | 306 | 0.805 | 0.742 | FAIL |
| 242 | y_only | honest | 232 | 0 | 1 | 0 | 1 | 1 | 0 | 0 | +0 | 510 | 0.998 | 0.998 | PASS |
| 242 | y_only | prev_row | 232 | 0 | 205 | 201 | 21 | 4 | 197 | 199 | +4 | 286 | 0.986 | 0.566 | PASS |
| 242 | y_only | hard_alt | 232 | 0 | 213 | 159 | 8 | 54 | 17 | 153 | +142 | 291 | 0.843 | 0.674 | FAIL |
| 243 | x_only | honest | 205 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | 507 | 0.990 | 1.000 | PASS |
| 243 | x_only | prev_row | 205 | 5 | 182 | 180 | 17 | 2 | 179 | 178 | +1 | 308 | 0.978 | 0.615 | PASS |
| 243 | x_only | hard_alt | 205 | 5 | 190 | 115 | 7 | 75 | 9 | 112 | +106 | 310 | 0.795 | 0.762 | FAIL |
| 243 | y_only | honest | 245 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | 512 | 1.000 | 1.000 | PASS |
| 243 | y_only | prev_row | 245 | 0 | 218 | 217 | 21 | 1 | 211 | 215 | +6 | 273 | 0.996 | 0.535 | PASS |
| 243 | y_only | hard_alt | 245 | 0 | 224 | 164 | 6 | 60 | 12 | 159 | +152 | 282 | 0.825 | 0.668 | FAIL |

### Clean planning comparison (honest combined vs midpoint-only vs full)

| Seed | View | Req | Full 64D OK | Unguarded OK (Req) | Honest Comb OK (Req) | Midpoint OK (Req) | Reply Benefit (pp) | Benefit Gate |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 241 | x_only | 217 | 512 | 512 (217) | 512 (217) | 458 (163) | +24.88 | PASS |
| 241 | y_only | 218 | 512 | 510 (218) | 510 (218) | 457 (165) | +24.31 | PASS |
| 242 | x_only | 209 | 511 | 508 (208) | 507 (207) | 450 (150) | +27.27 | PASS |
| 242 | y_only | 232 | 511 | 511 (231) | 510 (230) | 466 (186) | +18.97 | PASS |
| 243 | x_only | 205 | 512 | 507 (205) | 507 (205) | 455 (153) | +25.37 | PASS |
| 243 | y_only | 245 | 512 | 512 (245) | 512 (245) | 462 (195) | +20.41 | PASS |
