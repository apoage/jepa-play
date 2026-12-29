# Round 177 · Two learned values select reports for working memory

The frozen [history controller](history-control.md) can now use two relevant reports interleaved with two unrelated ones. On new orderings it passed **64 of 64 groups at every delay in all three fits**. A fixed threshold did just as well. In [round 169](keyed-history.md), a wider controller trained on the full observation passed zero of 64 groups on its own held set.

## What changed

The controller has 12,810 active FP32 values and stores 18,542 including training components. Each report proposes an update of the frozen GRU from its sign. A learned scale and bias convert the sum of the 31 elementwise key products to a write logit. A positive logit commits both the hidden state and previous action. Otherwise they stay unchanged. All four proposed actions count, including on skipped writes. Python supplies the four-report phase, key products and sign-only inputs. The learned part of matching is a threshold on a supplied dot product.

Training predicts the stopped hidden state reached by showing the same controller the two relevant signs alone. The target generator therefore knows which reports belong together. It supplies no per-step write labels to the endpoint loss. Training interpolates with a sigmoid and assumes ADVANCE on a committed write. Evaluation uses the actual proposed action. At the end of the reports, the GRU controls inspection, verification, answering and refusal. With no keyed reports the prior input paths are unchanged.

| Method or intervention | Held groups per fit and delay |
|---|---:|
| Endpoint training | 64 |
| Direct write labels | 64 |
| Authored dot product above 0.5 | 64 |
| Shuffled endpoint targets | 0 |
| Always write or use the original controller without the gate | 0 |
| Reset state, swap report keys or erase them | 0 |

For each seed and each delay the learned endpoint gate made 196,608 correct write or skip decisions out of 196,608. Many repeat the same key comparison. The old 20 conditions and familiar ordering also passed every group. The task deliberately flags unreliable first sources with disagreeing signs. **Silent corruption still defeated the controller in every group** on the separate stress test. Keep the scripted rule as a tied control. This result establishes neither learned similarity nor general reliability estimation.

## Run a named example

Use the policy files from round 164 in FITS. With a fresh GATES directory run the following under a GPU lease for seeds 11, 12 and 13. For evaluation put the corresponding policy files alongside the gate files. Run the evaluation first with `--dev`, then with a fresh output directory without the flag.

```bash
python -m experiments.report_fit FITS/policy-11.npz GATES --seed 11
python -m experiments.report_eval GATES DEV11 --seed 11 --dev
python -m experiments.report_eval GATES PRIMARY11 --seed 11
JAX_PLATFORMS=cpu python -m demos.selective_report FITS GATES kitchen.html \
  --seed 11 --cue kitchen --report kitchen 1 --report roof 1 \
  --report roof 1 --report kitchen -1 --row kitchen 1 -1 \
  --row roof 1 1 --row kitchen 1 none
```

The example keeps the kitchen reports, skips both roof reports, inspects the first kitchen row, verifies it and refuses after the contradiction. Seven text segments have seven ordered latent tiles. Names generate deterministic keys. No language model runs. The interactive path stops immediately on an invalid prefix proposal. Benchmark replay keeps recording for diagnosis and marks that group incorrect.

The 512 training prefixes use seed 900000, ABAB or BABA, random unit keys and independent signs. Shuffle seed 901001. Adam 0.03, batch 64, 1,500 steps, JAX FP32 highest. Fit 11 used a CMP 170HX and fits 12 and 13 each used an RTX 3090. Development world 11 preceded worlds 901500–901563. Each world at gaps 1, 2 and 4 must pass both ABBA and BAAB across signs, distractor pairs, four source conditions and twelve underlying variants, plus retention. The gate required 58 joint groups per fit and delay, over 99% write agreement, no prefix, premature answer, false refusal, illegal verification or read-count errors, and a 20-group margin on the held layouts over shuffled, always-write, original, reset and swapped keys.

Independent review verified all 18 archive digests and reconstructed the nine primary decisions. It checked the recorded decisions and read bounds. It did not independently regenerate environment truth, repeat the fits or certify policy provenance. The error gate aggregates the counters emitted by each scorer. Missing-primary legacy modes do not emit separate prefix or count-error fields. Prefix action logits were not archived or independently checked for finiteness.
