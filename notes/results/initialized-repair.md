# Round 188 · Every final goal correct, one broken internal update

A 65-value sensor initialized by hand enabled the frozen [exchange planner](route-recovery.md) to finish **9,216 of 9,216 runs**. Further predictive training changed eight parameters and produced the same terminal count. Both versions violated the zero-collision requirement. In one five-slot named world with a dropped command, fit 12 temporarily sent one prior state to multiple destinations. Physical replay found the right final arrangement despite that error.

| Correct STOP out of 3,072 runs | Normal | Dropped | Redirected |
|---|---:|---:|---:|
| Original two-state comparison | 3,072 | 3,072 | 34 |
| Random sensor | 93 | 2 | 1 |
| Conventional predictive fit | 2,993 | 2,974 | 1,158 |
| Authored initialization | 3,072 | 3,072 | 3,072 |
| Authored then fitted | 3,072 | 3,072 | 3,072 |
| Authored then fitted to shuffled readings | 3,055 | 3,056 | 205 |
| Nearest prior source | 3,072 | 3,072 | 3,072 |

## Which part did the work?

Two tanh units encode a discrepancy between a reading's proximity and its address. They compare log squared distance with log(0.04). We designed their signs for squared distances at most 0.01 or at least 0.16. The region in between is ambiguous. Fourteen other units started and stayed at zero. The head has 65 stored values, nine potentially active. The frozen planner has 4,435 values. The simulation supplies a fixed projection, addresses and two noisy readings. The predictor uses the inferred participants to update the latent arrangement. A frozen learned command head chooses the next action or STOP.

The authored and refined versions had no wrong stops, exact first participants in every run and identical clean tapes to the two-state comparison. Each reproduced the entire source path in 9,215 runs. The nearest rule did so in all 9,216. The extra training delivered no observed terminal gain over construction.

## Gates and reproduction

Use the [round 187 private layout and training procedure](route-recovery.md#reproduce) for the frozen inputs and conventional fits. From that directory with this checkout importable, run the following stages under one GPU lease in FP32 highest precision. Use a fresh output directory. We ran controls separately with identical inputs.

```bash
python -m experiments.sensor_init init.npz
for stage in controls before fit after; do
  if [ "$stage" != fit ]; then python -m experiments.initialized_repair "$stage" --dev; fi
  python -m experiments.initialized_repair "$stage"
done
```

The operator, command head and binary comparison use seeds 11–13. Three predictive fits and three shuffled fits start from the same analytic weights. Training uses 512 four-slot worlds, seed 950000, shuffle 950001, 2,000 Adam updates at 0.01 and batch 64. Loss is next-state latent MSE. Development uses 16 worlds, seed 11. At test, for each N in 5 and 8, use 256 worlds and seeds 958500 + N for random vectors or distinct labels, 958600 + N for nonzero cyclic shifts, 958700 + N for observation noise and 958800 + N for hidden positions. During fitting and development a redirection exchanges the first requested slot with a third. At test the second requested slot moves instead. Only the first command can fail. The planner gets N + 3 ticks. Runs share worlds across fits and arms.

Each cell requires at least 99% correct STOP, first flags and exact source paths separately, zero wrong stops or collisions, identical clean tapes to binary, and at most one percentage point loss in normal and dropped accuracy against conventional fitting. For each seed and domain pool the two sizes and require at least 25 percentage points more correct redirected runs than conventional fitting. Both authored arms passed three of six combined comparisons. On fit 11 conventional fitting already solved 512/512 random and 511/512 named runs, so the required gain was impossible. We kept the criterion. Each zero counts observed errors in 256 runs per cell. Even under independent sampling, zero errors in 256 trials gives a one-sided 95% upper bound of about 1.16% per cell. Reused worlds prevent treating all the comparisons as independent. Training additionally required a five-point gain over direct construction without safety or retention loss. It failed. Call `experiments.repair_gates.summarize` on the three parsed primary score dictionaries in controls, before, after order. Independent physical replay reconstructed all pointers and decisions from the recorded arrays.
