# Register-v0 · Revise a choice before acting

Open [the standalone replay](register-v0.html) in a browser with JavaScript enabled. It works offline without weights. With goal 0 the model chooses start **0**. Change the goal to 1 and it chooses **1**. Exchange instructions 5 and 6 and the answer becomes **5**. Try exchanging 6 and 7 instead. Those instructions are identical.

The second example uses a different program. In history 177, two possible repairs suggest different starts. The host asks which start reaches goal 4. Compare honest repair B with a substituted reply under A. The observations match, and the same final choice is wrong under A. A missing reply or an erased memory leads the rule to decline.

These are selected, exposed development examples. The HTML embeds four runs of the first program from J1705 and six views of one history from J1711. Its controls switch between recorded decisions. The visual beside each segment is the original tile or the recorded middle strip of that tile.

## Run from the checkout root

Use the project Python environment. The command line examples need local artifacts from the project's experiment archive. They are outside Git. Set `REGISTER` to an external directory containing the files below, or substitute their actual paths. The two files named `11-forecast.npz` have different roles. The loaders verify the bytes before opening each archive.

| Archive source | Suggested local name | SHA256 |
|---|---|---|
| J1636 forecast seed 11, final fit | `fit/11-forecast.npz` | `6dae9b9e0c69c7f9e71236c3e07c2ee35508d8df961e9a646b980f8cd66c363c` |
| J1703 revision traces | `revision/traces.npz` | `27b26bcf334afef580380f0276094439db1d9b4a62d683a74ae187cc0c776cfb` |
| J1708 fixed comparisons | `boundary/11-forecast.npz` | `e9f8e49ae66b147ddde47796ab51068f9248618d62aa04f927f57d4f00ae1491` |
| J1711 selective question decisions | `questions/11-forecast-select.npz` | `6abead7b2337fc59592e714c2006497c4cc145ab4e0dd0f62fd29ddee81f8649` |

Use the **fit alone** for JAX inference. The default CLI presents starts in numerical order. The recorded browser example retains its original shuffled candidate order. Arithmetic wraps modulo eight, `left` and `right` rotate three bits and each `swap` opcode exchanges two values. Use `--ops` to supply all eight instructions. The CLI counts instruction positions from one.

```bash
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m demos.register_v0 revise "$REGISTER/fit/11-forecast.npz" --goal 0 --new-goal 1 --swap 5
python -m demos.register_v0 revise "$REGISTER/fit/11-forecast.npz" --terminal
```

Use **only the three result archives** for stored replay. Change `--world` to 1 to select repair B. Other modes include `missing`, `off`, `untrusted-true`, `untrusted-lie`, `covert` and `cleared`. Replay checks the recorded actions against the authored rule and uses no model inference.

```bash
python -m demos.register_v0 replay "$REGISTER/revision/traces.npz" \
  "$REGISTER/boundary/11-forecast.npz" "$REGISTER/questions/11-forecast-select.npz" \
  --history 177 --world 0 --mode honest
```

## What to inspect

- [Frozen inference](../experiments/register_v0.py) uses 12,576 online FP32 values. Each opcode indexes a learned 32 × 32 map. The model normalizes each predicted state and scores it against the requested goal. The host enumerates starts and requires a unique maximum. A new goal costs no recurrent transitions. `Memory.swap` invalidates the changed suffix and returns a fresh tape. Python positions start at zero.
- `--terminal` compares all eight changed two-step forecasts to the previous winner's state just after that pair. This costs 16 transition products and leaves the original tape unchanged. The unchanged suffix is bijective, so reaching the same intermediate state suffices. Errors in the previous winner or its predicted state can propagate. This shortcut has no established extension to merging states.
- [Question policy](../experiments/register_questions.py) consumes predicted winner slots. For two possible swaps, stack the two `Memory.repair_scores` tables, then call `winners`, `question` and `finish`. The host supplies alternative edits, trust flags, costs and the cheapest separating probe among offsets 1–3. One signed reply slot survives three blank ticks while both prediction tables remain available. Charging the service excludes prediction work. There is no learned query policy or demonstrated transfer.
- [CLI](register_v0.py) queues a latent snapshot under each query and segment ID before printing the text. A FIFO renderer produces 16 × 16 RGB tiles. After text emission the terminal shows row 8 and the digest of each tile. Revision uses the winning forecast, averaging tied states. J1711 uses paired start codes and repeats the chosen code on commitment.

The [focused tests](../tests/test_register_v0.py) use synthetic maps and the small embedded examples. Run `python -m pytest -q tests/test_register_v0.py` without any model artifacts. They check state reuse, score ordering, question costs, missing and substituted evidence, segment coverage and text delivery with a blocked renderer.
