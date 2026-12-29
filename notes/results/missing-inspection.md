# Round 156 · Inspect, compare or abstain

**One frozen recurrent controller chose when to inspect, when to answer and when to refuse.** All three imitation-trained fits succeeded on every episode, including the longer gap. A public threshold rule with one sign of memory also solved the task. The JEPA-assisted variants had more errors.

## A paired test of missing evidence

The [inspection task](selective-inspection.md) requires two observations. Here either inspection can fail to reveal its sign. The controller receives no missing-data flag. The sign channel is zero before inspection, and still zero if the inspection fails. The previous action tells the recurrent policy whether it just asked. An answer before seeing both signs, even a lucky one, is a failure. An abstention is correct only after observing missing evidence.

The same weights run three times on each underlying stream. Only the hidden response changes. A single correct group requires all three starting offsets, all four sign pairs and all three evidence conditions. The 64 world seeds repeat across gaps. There are 6,912 episodes per fit, including 2,304 with both signs available. These are paired variants, not independent samples.

| Control objective | Fit 11 | Fit 12 | Fit 13 | Premature answers across fits |
|---|---|---|---|---:|
| Imitation only | 64/64/64 | 64/64/64 | 64/64/64 | 0 |
| Imitation plus JEPA | 64/63/49 | 62/61/48 | 64/64/57 | 12 |
| Shuffled prediction actions | 64/63/54 | 63/63/49 | 64/63/60 | 16 |
| Reset imitation state each step | 0/0/0 | 0/0/0 | 0/0/0 | 0 |
| Hide all reveals from imitation | 0/0/0 | 0/0/0 | 0/0/0 | 0 |

Entries show groups out of 64 at gaps of 1, 2 and 4. Every imitation-only fit had to pass at least 58 per gap, lead each matched ablation by 20, give no premature answers in any mode and never refuse complete evidence. All passed. Erasing signs forces a hard distinction between refusing and being correct. That control failed all 2,304 complete episodes per fit. Auxiliary training is a descriptive comparison. There was no selection of predictive fits for deployment.

## What is learned

A width-38 GRU selects one of five actions at each step from the previous command, current observation and recurrent state. It has 12,737 active FP32 parameters (50,948 bytes), plus 38 recurrent values. A checkpoint stores 18,431 model values including training-only auxiliary weights and the EMA encoder. Each decision costs one encoder and GRU step plus a five-way readout. The simulator never selects a winning rollout. The controller runs without a teacher or external knowledge store.

The harness supplies the cue product, cleanly separated similarities, two-inspection budget, sign channel, missing convention and discrete action meanings. The labels come from an authored expert. The scripted threshold control has the public observations and a sign register. Neither success establishes general uncertainty awareness, transfer to contradictory reports or autonomous language reasoning. This challenger is separate from the [33-weight register](label-stream.md) and the released flagship.

## Reproduce

Use the [driver](../../experiments/missing_run.py) with fresh directories. Train under the GPU lease. Use fit seeds 11–13, 128 worlds from 785000, gaps 1 and 2, all three conditions with equal row sampling, 2,000 Adam steps at 0.001, batches of 64 and FP32. The auxiliary uses the preceding round's corrected distractor interventions. Development uses world 11. Held worlds 785500–785563 run at gaps 1, 2 and 4. Checkpoint hashes matched before and after scoring. [Independent scoring](../../experiments/inspect_missing_score.py) reconstructs the terminal decisions from commands. A separate check on all 144 arm, mode and gap cells confirmed that paired action sequences never diverged before the failed reveal.

```bash
.venv/bin/python -m experiments.missing_run "$FITS"
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.missing_run "$OUTPUT" --evaluate "$FITS"
for mode in complete first second; do
  JAX_PLATFORMS=cpu .venv/bin/python -m demos.inspect_trace "$FITS/policy-11.npz" "$mode.html" \
    --seed 785500 --gap 4 --lead 2 --a 1 --b -1 --mode "$mode"
done
```

The example used local policy-11.npz with SHA-256 `af49bf6ab4451d68d1cdcc1c22121a436d8f3f785035dee5795269b15ea53e5e`. It answered DIFFERENT at step ten, refused at step four when the first sign was missing, and refused at step ten when the second sign was missing. The three rendered sequences matched the recorded actions. Every emitted text segment has an asynchronous tile derived from that step's hidden state.

## Interactive replay

Build a self-contained HTML file for the same three observations. Step through the decisions with Back, Next or the slider. Switching scenarios keeps the current step where possible. Each panel shows the public cue score, revealed sign, chosen action and its latent tile.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m demos.evidence_viewer "$FITS/policy-11.npz" inspection.html
```
