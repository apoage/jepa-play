# Round 168 · A one-token answer often fails after a trade

Both teachers answered the unchanged ownership questions correctly in all 32 calibration pairs. On held questions about two trades **neither model returned a single valid first token**. This disqualifies both as donors under this interface. The available output cannot tell us whether either model could solve the task with another decoding protocol.

| Teacher | Calibration 0 trades | Calibration 1 | Held 1 | Held 2 | Invalid calibration / held |
|---|---:|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507 | 32 | 0 | 0 | 0 | 57 / 128 |
| Qwen3-8B | 32 | 2 | 3 | 0 | 41 / 107 |
| Keep initial ownership | 32 | 16 | 16 | 0 | 0 / 0 |

Counts are complete pairs out of 32. The two prompts exchange the initial holders and keep the question, trade program and word bag. Fixed, question-only and word-bag functions have a zero complete-pair ceiling. The original owner of one item remains in place after the first trade, so half those pairs require no update. Both relevant items move after two trades. The templates, vocabulary and depth distribution change together. Neither the effect of depth nor the effect of teacher size is isolated.

The [probe](../../experiments/exchange_probe.py) shuffles prompts using 865000 and 865500. It crosses two sets of three actors, two sets of three objects, two orders, two queried roles, two requested objects and two orientations per depth. Each teacher must complete at least 90% per depth and beat deterministic cue controls and, after a trade, the initial-ownership script by 20 percentage points on both splits. Individual answers including invalids were 69/128 and 84/128 on calibration, 0/128 and 15/128 on held prompts. A null records an argmax outside the two allowed tokens. It does not imply refusal.

Use the [round 165 protocol](donor-screen.md) with `--exchange`, the exchange vocabulary from `exchange_probe.lexical()`, 24 disjoint native IDs per split including leading spaces, prompt strings from `exchange_probe.prompts(split)` and local `exchange_probe.score(split, replies)`. The runner used the corresponding lexical sizes in its preflight. There was no retry, prompt repair, activation collection or transfer. A second implementation parsed the statements and verified every pair and score.
