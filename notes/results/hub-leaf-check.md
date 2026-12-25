# Hub-to-leaf check: compact per-relation maps for swap localization (J89)

J25 system fitted once (`nav_seed=23`, `visual_seed=25`, `depth=2`),
teacher off, external store off.
Two float32 JAX ridge maps (`64 -> 16`, `ridge=0.0001`, `cosine >= 0.75`, `extra_param_bytes=8192`).

- **Device:** NVIDIA GeForce RTX 3090
- **Primary gates passed:** `True`

## Results

| Category | Correct | Abstain | Wrong | Total | Incorrect facts | Raw calls (arm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | 240 | 0 | 0 | 240 | 0 | 7520 |
| affected | 0 | 320 | 0 | 320 | 0 | 7520 |
| unaffected | 160 | 0 | 0 | 160 | 0 | 7520 |

## Paired comparison vs saved J88

- `control_j87`: matched=720, transitions={'correct_to_correct': 400, 'wrong_to_abstain': 320}
- `triangle_j88`: matched=720, transitions={'abstain_to_abstain': 320, 'abstain_to_correct': 160, 'correct_to_correct': 240}

## Gates

- `clean_240_exact`: `True`
- `affected_all_abstain`: `True`
- `unaffected_ge_144`: `True`
- `zero_wrong_finals`: `True`
- `zero_incorrect_emitted_facts`: `True`
- `visual_coverage_complete`: `True`
- `aux_bytes_le_8192`: `True`
- `passed`: `True`

## Mandatory diagnostic (not a gate)

- True destinations accepted: `80/80`
- Wrong same-role destinations accepted: `4/3120`
- Max wrong cosine: `0.750162`
- False accept examples: `4`

## Assumptions and limitations

- **Learned redundancy intact:** Both compact ridge maps are fit on clean data before corruption and assumed intact at inference.
- **Memorization:** Each map memorizes the same 40 hub->leaf facts per relation; there is no generalization claim to unseen entities.
- **Simulated post-fit errors:** Evaluates only coherent 4-slot bidirectional swaps applied after fitting.
- **No safety guarantees:** Acceptance depends on cosine >= 0.75 over fixed 16-d hashed leaf codes; no general robustness or safety guarantee.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.hub_leaf_check
JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_hub_leaf_check.py tests/test_triangle_check.py
```
