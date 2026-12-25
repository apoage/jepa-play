# J35 Stop-Early Retrieval: How Many Lookup Calls Can We Skip?

Interleaved placement schedule over local pairs `(0,0), (0,1), (1,0), (1,1)`, trying `middle`, then `first`, then `last` for each pair. Only queries unresolved after local H=2 and H=5 access the store. This measures physical store calls only, not wall-clock speedup.

- **Backend:** `gpu`
- **Seeds:** `[41, 42, 43]`
- **All seeds pass:** `True`
- **Config:** `dim=12`, `n_local_per_map=96`, `n_ext_indexed=8`, `n_ext_per_map=96`, `queries=448` (64 ext + 64 abs per position, 64 local L=3), `sigma=0.03`, `ridge=0.001`, `noise_std=0.01`, `tie_atol=1e-12`

## Seed 41 (pass=`True`, data=`True`)

- Cluster recovery: `192/192` (swap=`0`)
- Base LOO q95: `0.044792` rad; L3 cutoff: `0.077582` rad
- Physical lookup calls: primary=`3132` (68.0% of control), control=`4608`
- 8-entry map comparisons: primary=`25056`, control=`36864`
- Rerank work (separate from query budget): primary=`1909` reranks / `78612` candidate plans; control=`384` reranks / `30420` candidate plans; prefix_4 (derived, 0 new physical calls)=`384` reranks / `15576` candidate plans
- Disjoint check: `{'start_hits': 0, 'goal_hits': 0, 'intermediate_hits': 0}`
- Alternative-plan check: `{'absent_local_alt_hits': 0, 'absent_ext_alt_hits': 0, 'external_local_alt_hits': 0}`

| Arm | Set | Total | Exact | Abstain/Tie | Wrong | Calls | Map Cmp | Med | Worst | Reranks | Cand Evals |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| primary | ext_first | 64 | 64 | 0 | 0 | 271 | 2168 | 4.0 | 11 | 222 | 7260 |
| primary | ext_middle | 64 | 64 | 0 | 0 | 267 | 2136 | 4.0 | 10 | 217 | 7332 |
| primary | ext_last | 64 | 64 | 0 | 0 | 290 | 2320 | 3.0 | 12 | 229 | 7608 |
| primary | abs_first | 64 | 0 | 64 | 0 | 768 | 6144 | 12.0 | 12 | 418 | 19188 |
| primary | abs_middle | 64 | 0 | 64 | 0 | 768 | 6144 | 12.0 | 12 | 417 | 19140 |
| primary | abs_last | 64 | 0 | 64 | 0 | 768 | 6144 | 12.0 | 12 | 406 | 18084 |
| primary | local_l3 | 64 | 64 | 0 | 0 | 0 | 0 | 0.0 | 0 | 0 | 0 |
| control | ext_first | 64 | 64 | 0 | 0 | 768 | 6144 | 12.0 | 12 | 64 | 5148 |
| control | ext_middle | 64 | 64 | 0 | 0 | 768 | 6144 | 12.0 | 12 | 64 | 5160 |
| control | ext_last | 64 | 64 | 0 | 0 | 768 | 6144 | 12.0 | 12 | 64 | 5220 |
| control | abs_first | 64 | 0 | 64 | 0 | 768 | 6144 | 12.0 | 12 | 64 | 5016 |
| control | abs_middle | 64 | 0 | 64 | 0 | 768 | 6144 | 12.0 | 12 | 64 | 5004 |
| control | abs_last | 64 | 0 | 64 | 0 | 768 | 6144 | 12.0 | 12 | 64 | 4872 |
| control | local_l3 | 64 | 64 | 0 | 0 | 0 | 0 | 0.0 | 0 | 0 | 0 |
| prefix_4 | ext_first | 64 | 37 | 27 | 0 | 256 | 2048 | 4.0 | 4 | 64 | 2640 |
| prefix_4 | ext_middle | 64 | 45 | 19 | 0 | 256 | 2048 | 4.0 | 4 | 64 | 2724 |
| prefix_4 | ext_last | 64 | 34 | 30 | 0 | 256 | 2048 | 4.0 | 4 | 64 | 2580 |
| prefix_4 | abs_first | 64 | 0 | 64 | 0 | 256 | 2048 | 4.0 | 4 | 64 | 2532 |
| prefix_4 | abs_middle | 64 | 0 | 64 | 0 | 256 | 2048 | 4.0 | 4 | 64 | 2520 |
| prefix_4 | abs_last | 64 | 0 | 64 | 0 | 256 | 2048 | 4.0 | 4 | 64 | 2580 |
| prefix_4 | local_l3 | 64 | 64 | 0 | 0 | 0 | 0 | 0.0 | 0 | 0 | 0 |

## Seed 42 (pass=`True`, data=`True`)

- Cluster recovery: `192/192` (swap=`0`)
- Base LOO q95: `0.048812` rad; L3 cutoff: `0.084544` rad
- Physical lookup calls: primary=`3188` (69.2% of control), control=`4608`
- 8-entry map comparisons: primary=`25504`, control=`36864`
- Rerank work (separate from query budget): primary=`1894` reranks / `77196` candidate plans; control=`384` reranks / `29424` candidate plans; prefix_4 (derived, 0 new physical calls)=`384` reranks / `14832` candidate plans
- Disjoint check: `{'start_hits': 0, 'goal_hits': 0, 'intermediate_hits': 0}`
- Alternative-plan check: `{'absent_local_alt_hits': 0, 'absent_ext_alt_hits': 0, 'external_local_alt_hits': 0}`

| Arm | Set | Total | Exact | Abstain/Tie | Wrong | Calls | Map Cmp | Med | Worst | Reranks | Cand Evals |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| primary | ext_first | 64 | 64 | 0 | 0 | 289 | 2312 | 4.0 | 11 | 221 | 7092 |
| primary | ext_middle | 64 | 64 | 0 | 0 | 249 | 1992 | 4.0 | 10 | 200 | 6504 |
| primary | ext_last | 64 | 64 | 0 | 0 | 346 | 2768 | 6.0 | 12 | 251 | 8520 |
| primary | abs_first | 64 | 0 | 64 | 0 | 768 | 6144 | 12.0 | 12 | 419 | 19296 |
| primary | abs_middle | 64 | 0 | 64 | 0 | 768 | 6144 | 12.0 | 12 | 409 | 18576 |
| primary | abs_last | 64 | 0 | 64 | 0 | 768 | 6144 | 12.0 | 12 | 394 | 17208 |
| primary | local_l3 | 64 | 64 | 0 | 0 | 0 | 0 | 0.0 | 0 | 0 | 0 |
| control | ext_first | 64 | 64 | 0 | 0 | 768 | 6144 | 12.0 | 12 | 64 | 4908 |
| control | ext_middle | 64 | 64 | 0 | 0 | 768 | 6144 | 12.0 | 12 | 64 | 4944 |
| control | ext_last | 64 | 64 | 0 | 0 | 768 | 6144 | 12.0 | 12 | 64 | 4908 |
| control | abs_first | 64 | 0 | 64 | 0 | 768 | 6144 | 12.0 | 12 | 64 | 5028 |
| control | abs_middle | 64 | 0 | 64 | 0 | 768 | 6144 | 12.0 | 12 | 64 | 4908 |
| control | abs_last | 64 | 0 | 64 | 0 | 768 | 6144 | 12.0 | 12 | 64 | 4728 |
| control | local_l3 | 64 | 64 | 0 | 0 | 0 | 0 | 0.0 | 0 | 0 | 0 |
| prefix_4 | ext_first | 64 | 34 | 30 | 0 | 256 | 2048 | 4.0 | 4 | 64 | 2496 |
| prefix_4 | ext_middle | 64 | 44 | 20 | 0 | 256 | 2048 | 4.0 | 4 | 64 | 2508 |
| prefix_4 | ext_last | 64 | 28 | 36 | 0 | 256 | 2048 | 4.0 | 4 | 64 | 2364 |
| prefix_4 | abs_first | 64 | 0 | 64 | 0 | 256 | 2048 | 4.0 | 4 | 64 | 2424 |
| prefix_4 | abs_middle | 64 | 0 | 64 | 0 | 256 | 2048 | 4.0 | 4 | 64 | 2520 |
| prefix_4 | abs_last | 64 | 0 | 64 | 0 | 256 | 2048 | 4.0 | 4 | 64 | 2520 |
| prefix_4 | local_l3 | 64 | 64 | 0 | 0 | 0 | 0 | 0.0 | 0 | 0 | 0 |

## Seed 43 (pass=`True`, data=`True`)

- Cluster recovery: `192/192` (swap=`1`)
- Base LOO q95: `0.044274` rad; L3 cutoff: `0.076684` rad
- Physical lookup calls: primary=`3016` (65.5% of control), control=`4608`
- 8-entry map comparisons: primary=`24128`, control=`36864`
- Rerank work (separate from query budget): primary=`1746` reranks / `67608` candidate plans; control=`384` reranks / `28020` candidate plans; prefix_4 (derived, 0 new physical calls)=`384` reranks / `14916` candidate plans
- Disjoint check: `{'start_hits': 0, 'goal_hits': 0, 'intermediate_hits': 0}`
- Alternative-plan check: `{'absent_local_alt_hits': 0, 'absent_ext_alt_hits': 0, 'external_local_alt_hits': 0}`

| Arm | Set | Total | Exact | Abstain/Tie | Wrong | Calls | Map Cmp | Med | Worst | Reranks | Cand Evals |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| primary | ext_first | 64 | 64 | 0 | 0 | 255 | 2040 | 2.5 | 11 | 203 | 5916 |
| primary | ext_middle | 64 | 64 | 0 | 0 | 177 | 1416 | 2.0 | 10 | 158 | 4344 |
| primary | ext_last | 64 | 64 | 0 | 0 | 280 | 2240 | 3.0 | 12 | 222 | 7044 |
| primary | abs_first | 64 | 0 | 64 | 0 | 768 | 6144 | 12.0 | 12 | 385 | 16560 |
| primary | abs_middle | 64 | 0 | 64 | 0 | 768 | 6144 | 12.0 | 12 | 395 | 17304 |
| primary | abs_last | 64 | 0 | 64 | 0 | 768 | 6144 | 12.0 | 12 | 383 | 16440 |
| primary | local_l3 | 64 | 64 | 0 | 0 | 0 | 0 | 0.0 | 0 | 0 | 0 |
| control | ext_first | 64 | 64 | 0 | 0 | 768 | 6144 | 12.0 | 12 | 64 | 4680 |
| control | ext_middle | 64 | 64 | 0 | 0 | 768 | 6144 | 12.0 | 12 | 64 | 4572 |
| control | ext_last | 64 | 64 | 0 | 0 | 768 | 6144 | 12.0 | 12 | 64 | 4812 |
| control | abs_first | 64 | 0 | 64 | 0 | 768 | 6144 | 12.0 | 12 | 64 | 4620 |
| control | abs_middle | 64 | 0 | 64 | 0 | 768 | 6144 | 12.0 | 12 | 64 | 4740 |
| control | abs_last | 64 | 0 | 64 | 0 | 768 | 6144 | 12.0 | 12 | 64 | 4596 |
| control | local_l3 | 64 | 64 | 0 | 0 | 0 | 0 | 0.0 | 0 | 0 | 0 |
| prefix_4 | ext_first | 64 | 38 | 26 | 0 | 256 | 2048 | 4.0 | 4 | 64 | 2460 |
| prefix_4 | ext_middle | 64 | 55 | 9 | 0 | 256 | 2048 | 4.0 | 4 | 64 | 2496 |
| prefix_4 | ext_last | 64 | 38 | 26 | 0 | 256 | 2048 | 4.0 | 4 | 64 | 2484 |
| prefix_4 | abs_first | 64 | 0 | 64 | 0 | 256 | 2048 | 4.0 | 4 | 64 | 2544 |
| prefix_4 | abs_middle | 64 | 0 | 64 | 0 | 256 | 2048 | 4.0 | 4 | 64 | 2580 |
| prefix_4 | abs_last | 64 | 0 | 64 | 0 | 256 | 2048 | 4.0 | 4 | 64 | 2352 |
| prefix_4 | local_l3 | 64 | 64 | 0 | 0 | 0 | 0 | 0.0 | 0 | 0 | 0 |

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false orch-res run gpu -- .venv/bin/python -m experiments.stop_early
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python -m pytest -q tests/test_stop_early.py
```

## Limitations and Risks

- **Orthogonality prior:** lookup keys use `W.T` as inverse for local actions.
- **Tiny search space:** fixed length-3 grammar (`{r-a-b, a-r-b, a-b-r}` and local `H<=5`) with an 8-entry linear-scan store and opaque IDs.
- **Mixture dependence:** overall call ratio depends on the fraction of resolvable queries (which can stop early) vs absent queries (which must exhaust all 12 calls).
- **Risk of early false accept:** stopping at the first unique acceptable plan could accept a spurious match before a better true map is retrieved if the cutoff is too loose or maps collide. No such false accepts occurred on seeds 41-43.
- **Lookup counts are not wall time:** rerank work is reported separately from query budget.
