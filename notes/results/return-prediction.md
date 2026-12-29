# Round 148 · A recurrent JEPA predicts where RETURN leads

**All three 16,222-parameter predictors identified the saved location in every held-out group.** They also predicted a direction close to the encoded observation after restoring it. The model received executed commands. It did not choose when to save, return or stop. A single hand-written register remains a perfect solution to this task.

## What had to be remembered

The [environment](../../experiments/return_world.py) shows two unfamiliar vectors, then distractors, then a different location. On one preview the agent saves its position. On the other it probes a dead edge. Neither operation moves the cursor. Swapping the two commands leaves the observed vectors, sequence length, mask and current location identical. Reversing the preview order changes which vector the same command sequence saves.

At the end, the simulator runs SAVE and RETURN on independent copies. The [model](../../experiments/return_core.py) predicts both results from the history and current observation. Its width-38 GRU sees an encoded vector plus an embedding for each executed action. It receives neither hidden state from the simulator nor the goal, identity or correct location. The online forecast requires no target encoder, teacher or external store.

## Results

A strict group requires all four combinations of order and save position to favor the correct encoded RETURN target over the other preview. Each column covers the same 64 fresh worlds. Only delays one and two occurred in training.

| Training | Fit seed | Delay 1 | Delay 2 | Delay 3 |
|---|---:|---:|---:|---:|
| Latent prediction | 11, 12, 13 each | 64 | 64 | 64 |
| Commands removed | Each | 0 | 0 | 0 |
| Commands shuffled during fitting | Each | 0 | 0 | 0 |
| Raw vector prediction | 11 | 46 | 40 | 41 |
| Raw vector prediction | 12 | 51 | 49 | 45 |
| Raw vector prediction | 13 | 46 | 42 | 40 |
| Explicit register copy | No training | 64 | 64 | 64 |

Over the nine latent fit and delay cells, the lowest mean RETURN cosine was 0.979, the lowest mean advantage over the alternative was 0.954, and the lowest mean SAVE cosine was 0.993. Minimum target and prediction effective ranks were 8.81 and 8.25. These barely clear the rank floor. The encoder can discard information, so the result establishes directional fidelity in the learned space only. The supervised model predicts raw vectors, a different and potentially harder objective.

## Protocol and gates

Use 256 worlds starting at 751000 and fit seeds 11–13. Each arm uses 1,500 Adam updates at 0.001 with batches of 128 and the same initialization and sample stream within seed. The latent objective uses both action outcomes with an EMA target encoder (4,256 additional training values, decay 0.99) and SIGReg weight 0.1 with 32 directions. Shuffle commands only at shared valid positions to avoid introducing SAVE from padding. Development world 11 precedes test seeds 751500–751563. The [runner](../../experiments/return_run.py) accepts two fresh directories under the GPU lease.

```bash
.venv/bin/python -m experiments.return_run "$FITS"
.venv/bin/python -m experiments.return_run "$SCORES" --evaluate "$FITS"
```

[Require](../../experiments/return_score.py) at least 90% strict success, at least 0.30 over each action control, mean margin at least 0.15, positive mean SAVE cosine and both effective ranks at least eight in every fit and delay. A separate gate requires mean RETURN cosine of at least 0.90 in each cell. The latter rules out merely predicting the difference of orthogonal previews, which would rank them correctly with cosine only 0.707. Both gates passed. The next question is whether this frozen prediction can support an actual decision to return or abstain when given a single query.
