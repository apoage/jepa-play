# Round 181 · Can a teacher recognize the outcome of an exchange?

**Neither teacher qualified.** The 8B checkpoint reached the required 44 of 48 pairs when nothing changed, then dropped to 7 after a single exchange. Both teachers chose a valid completion in every trial. The lack of a valid first token in the earlier test therefore cannot fully explain the failure.

| Frozen teacher | Unchanged pairs / 48 | One exchange / 48 | Individual answers / 192 |
|---|---:|---:|---:|
| Qwen3 4B Instruct 2507 | 37 | 11 | 116 |
| Qwen3 8B | 44 | 7 | 124 |

Only the 4B model cleared the ten-pair margin over the positive-depth controls. It failed the absolute accuracy gate. We stopped after calibration. No held cases were scored and no activations were transferred.

## What the teacher had to do

Instead of requiring a [single-token response](exchange-screen.md), we supplied all six arrangements of three objects as possible completions. The teacher ranked these by total conditional log probability, including separators and excluding an end token. A tie counts as invalid. Within each prompt the six continuations have equal token length. This measures recognition among supplied options. It cannot demonstrate free generation, a transferable operation or a gain in Knot.

We paired two worlds that exchange the initial holders, with the same word multiset, command sequence, question and candidate order but different correct answers. Both answers must be right. We varied the people, objects, presentation order, initial assignment and exchange program. Before model evaluation we removed a shortcut in which question order identified the program. With a trade, the question follows declaration order for either program. Zero-trade questions use two orders.

Calibration requires 44 complete pairs out of 48 at **each** of zero and one exchange. A qualified model must then meet the same gate on unseen one- and two-exchange examples. At positive depths it must beat each control by at least ten complete pairs. Fixed answers, the question alone and an unordered bag of words score zero complete pairs by construction. Keeping the initial state gets 48 with no exchange and zero otherwise. The held split changes the vocabulary and template together. The two teachers also differ in training and chat formatting, so a difference cannot isolate size.

## Numerical checks

We rejected the faster single-pass scoring path **before scoring either teacher**. First-example maximum logit errors of approximately 0.0000224 and 0.0000877 exceeded the 0.00001 limit. We kept the tolerance and returned to the original final-position projection at each prefix. Identical token histories are shared only within one question. Reference parity at every scored position of the six continuations and exact repeatability were checked on the first question per run. These checks do not cover the other 191 questions.

## Reproduce

Use the [frozen dense teacher protocol](donor-screen.md) with the round 168 lexical inventory. Build the public prompt and candidate dictionaries with `experiments.exchange_outcomes.public_cases("calibration")`. Run `python -m experiments.qwen_outcomes --serial --model MODEL --root ROOT --manifest HASHES --items ITEMS --prompts CASES --output NEW` for each licensed local teacher, one at a time under a GPU lease. Use JAX FP32 highest and the original tokenizer with the verified native chat framing. For Qwen3-8B include the empty thinking block. Check file and prompt digests before passing only the ordered choices to `experiments.exchange_outcomes.score`. Use seed 922000 for calibration, 922500 for the gated eval split. No sampling or training. Do not retry failed questions.
