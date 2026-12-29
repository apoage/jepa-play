# Round 175 · A synonym can send the planner to the wrong goal

**No fit passed.** Replacing exact labels with synonyms caused incorrect stops in every condition. At sixteen slots even the best shortest-plan count dropped from 510 to 139 out of 512. The planner still receives the entire desired arrangement.

| Slots | Exact shortest | Synonym shortest | Incorrect synonym stops | Synonym timeouts | Raw / projected cosine |
|---|---|---|---|---|---|
| 3 | 512, 512, 512 | 453, 458, 453 | 52, 52, 53 | 7, 2, 6 | 503 / 378 |
| 5 | 512, 512, 512 | 370, 389, 366 | 104, 120, 124 | 38, 3, 22 | 477 / 249 |
| 8 | 512, 512, 510 | 250, 299, 244 | 159, 202, 205 | 99, 9, 62 | 408 / 127 |
| 16 | 505, 510, 499 | 59, 139, 78 | 155, 354, 309 | 297, 13, 125 | 220 / 10 |

Triples are fits 11–13 on the same 512 worlds. Cosine counts complete assignments when every target independently selects the correct object, before and after projection. There is no tie repair. This baseline does not plan. The 384-dimensional representation retains useful evidence lost in the random 32-dimensional projection. The comparison cannot isolate encoder and policy errors.

We required 99% shortest on exact labels, 90% on synonyms, zero incorrect stops and timeouts in both, and a 25-point margin on multi-step synonym goals over cyclically shifted meanings, a frozen state and an untrained head. The margin held through eight slots and failed at sixteen. Exact labels had zero wrong stops, one timeout in fit 13 at eight slots and one and five timeouts in fits 12 and 13 at sixteen. Independent review replayed all 30,720 integer trajectories and counted saved nearest predictions. It did not rerun the model or the cosine calculation.

Use the frozen [four-slot planner](four-slots.md) and [cached MiniLM inputs](aliases.md). Run `python -m experiments.exchange_word_eval INPUTS FITS HEADS OUT`, first with `--dev` in another directory. Development seed 11, primary 891500 + N, JAX FP32 highest. For each row draw distinct identities from 32 existing canonical and synonym pairs. First quarter solved, second quarter one exchange, remainder random permutations. The model sees only the projected vectors using seed 438000. This measures new bindings of familiar words. No teacher runs at inference and no teacher transformation was extracted.
