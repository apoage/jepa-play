# Offline bundle: load and stream the J90 guarded navigator without refitting (J91)

Single J90 fit (`nav_seed=23`, `visual_seed=25`, `depth=2`),
saved as versioned non-pickle NPZ (`schema_version=1`), loaded in a fresh CPU subprocess
with only source/exemplar pairs passed on stdin.

- **All gates passed:** `True`
- **Bundle file bytes:** `911516` (limit `< 1258291`)
- **Aux sign-map bytes:** `8192`
- **Local weights bytes:** `1048576`
- **Vocab count:** `120`

## Summary

| Category | Total | Correct | Abstain | Wrong |
| --- | ---: | ---: | ---: | ---: |
| clean | 240 | 240 | 0 | 0 |
| unknown_source | 40 | 0 | 40 | 0 |
| unknown_exemplar | 40 | 0 | 40 | 0 |

## Gates

- `bundle_under_1_2_mib`: `True`
- `child_matches_parent_exact`: `True`
- `clean_240_correct`: `True`
- `unknown_80_abstain`: `True`
- `every_segment_paired`: `True`
- `passed`: `True`

## Disclosures

- Installed repository imports may include unused training constants; load_bundle does not read training rows, labels, or reports.
- Scope covers familiar names from the 40-triple pool plus synthetic unknown strings with intact weights.
- No general safety or out-of-distribution robustness claims are made.

## Commands

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.offline_bundle
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.offline_bundle --build /tmp/j90_bundle.npz
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.offline_bundle --load /tmp/j90_bundle.npz --demo Paris German --output-dir /tmp/j91_tiles
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_offline_bundle.py tests/test_sign_agreement.py
```
