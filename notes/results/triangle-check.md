# Triangle check: auxiliary endpoint associations for coherent swaps (J88)

J25 system fitted once (`nav_seed=23`, `visual_seed=25`, `depth=2`),
teacher off, external store off.
Auxiliary bidirectional JAX ridge maps (`width=128`, `ridge=0.0001`, `cosine >= 0.75`, `extra_param_bytes=131072`).

- **Device:** NVIDIA GeForce RTX 3090
- **Primary gates passed:** `False`

## Results

| Arm | Category | Correct | Abstain | Wrong | Total | Incorrect facts | Raw calls per arm |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| control_j87 | clean | 240 | 0 | 0 | 240 | 0 | 7680 |
| control_j87 | affected | 0 | 0 | 320 | 320 | 320 | 7680 |
| control_j87 | unaffected | 160 | 0 | 0 | 160 | 0 | 7680 |
| triangle_j88 | clean | 240 | 0 | 0 | 240 | 0 | 8960 |
| triangle_j88 | affected | 0 | 320 | 0 | 320 | 0 | 8960 |
| triangle_j88 | unaffected | 0 | 160 | 0 | 160 | 0 | 8960 |

The brief counted one triple per pair in its totals but specified both. Testing both doubles the counts. The same 90% threshold requires 144 of 160 unaffected answers. Neither half retained any.

## Gates

- `clean_240_exact`: `True`
- `affected_all_abstain`: `True`
- `unaffected_ge_90pct`: `False`
- `zero_wrong_finals`: `True`
- `zero_incorrect_emitted_facts`: `True`
- `visual_coverage_complete`: `True`
- `passed`: `False`

## Assumptions and limitations

- **Intact auxiliary maps:** The auxiliary bidirectional capital<->demonym ridge maps are trained on the same 40 familiar triples before corruption and are assumed intact at inference.
- **Error localization:** If a coherent swap breaks triangle agreement, the check abstains on the affected step; it does not localize which of the two leaf edges is corrupted.
- **Scope:** Evaluates only coherent 4-slot bidirectional swaps on disjoint pairs `(2k, 2k+1)` (20 pairs x 2 relations x 2 triples x 6 paths = 480 swap queries: 320 affected, 160 unaffected; plus 240 clean). No general safety claims.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.triangle_check
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_triangle_check.py tests/test_defer_check.py
```
