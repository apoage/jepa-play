# Round 155 · Learn when to inspect and when to answer

**A recurrent controller trained by imitation chose its own inspection times and answer on every held-out episode. Adding latent prediction failed the registered safety and advantage gates.** Keep the imitation-only controller as a reference. A short hand-written rule solved the task too.

## A decision at every step

Each stream contains two relevant positions among distractors. At most two inspections are allowed. The model sees 31 products of cue and observation coordinates plus a sign channel. The sign is hidden until inspection. Inspecting holds the cursor still. The policy sees its previous action and recurrent state, with no supplied phase, time, counter or list of candidate paths. It chooses advance, inspect, answer same or answer different. Answers end the episode. Even a lucky answer before both relevant signs are seen is a failure.

Python supplies the feature products, evidence channel, task grammar, budget and demonstration targets. All relevant dot products lie in [0.78, 0.92], all distractors in [−0.35, 0.35]. A rule that inspects when the sum exceeds 0.5 and remembers the first sign solves this world. The result is learned control within a separable synthetic task.

## Results

Each entry is the number of strict groups out of 64 at gaps of 1, 2 and 4 distractors. A group requires all three starting offsets and all four sign combinations. Worlds are shared across gaps. The longest gap is absent from training.

| Training | Fit 11 | Fit 12 | Fit 13 | Premature answers at gap 4 across fits |
|---|---|---|---|---:|
| Imitation only | 64/64/64 | 64/64/64 | 64/64/64 | 0 |
| Imitation plus JEPA | 64/63/61 | 64/64/60 | 63/64/47 | 26 |
| Shuffled prediction actions | 64/64/62 | 64/64/58 | 64/63/62 | 6 |
| Reset predictive state every step | 0/0/0 | 0/0/0 | 0/0/0 | 276 |

A fixed inspection schedule at positions zero and two passed zero strict groups. The public threshold rule solved every group. The reset control used the predictive weights only. No causal ablation of the imitation-only memory is implied.

The predictive arm needed 58 groups per fit and gap, zero premature answers and a lead of 20 over fixed and reset. All three fits answered prematurely at gap four. Predictive advantage further required no regression at short gaps, five extra groups over each matched control at gap four, and effective ranks of eight in both encoders. Target rank for fit 12 was 7.81. Imitation reached ceiling, leaving no room to demonstrate that advantage on this panel. Shuffling within trace type and step leaves timing cues intact. The policy-only comparison removes both the auxiliary loss and its regularizer. This does not isolate a cause of the regression.

## Inspect one decision sequence

For world 779501, lead 2 and gap 4, fit 13 trained by imitation inspected frames 2 and 7, then chose DIFFERENT. Reversing the second sign changed only its final action to SAME. The predictive fit inspected frames 2 and 6 and answered SAME prematurely in both cases. The [demo](../../demos/inspect_trace.py) reproduces these four command sequences from frozen checkpoints. It emits text immediately and renders a tile from each updated 38-coordinate hidden state on a separate thread.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m demos.inspect_trace "$FITS/policy-13.npz" trace.html \
  --seed 779501 --gap 4 --lead 2 --a 1 --b -1
```

## Reproduction and accounting

The [model](../../experiments/inspect_core.py) has 12,666 inference parameters, including the input encoder, previous-command embeddings, GRU and four logits. The forecast adds 1,400 parameters. The EMA target adds 4,256, for 18,322 FP32 values in each stored fit excluding training logs. The imitation-only archive retains the same layout. No transformer, external store or target encoder runs during control.

Train on 128 worlds starting at 779000 with gaps 1 and 2. Use fit seeds 11–13, 2,000 Adam steps at 0.001, batches of 64 paired traces and highest FP32 matmul precision. Imitate valid expert actions. Predictive arms additionally forecast the encoded next observation conditioned on the executed command using expert and intervention histories, 0.99 EMA decay and SIGReg weight 0.1. Hidden signs are unpredictable before inspection. Interventions inspect the first two distinct distractors. Preflight found the initial generator inspected one distractor twice. Exclude all initial fits. After correction all 3,072 training interventions were checked and all nine fits trained again before held scoring.

Use development world 11, then worlds 779500–779563. [Run](../../experiments/inspect_run.py) training under the GPU lease and evaluate on CPU using fresh directories. Frozen hashes were checked before and after scoring. Rank uses distinct unpadded expert observations after rollout. The [scorer](../../experiments/inspect_score.py) reconstructs the cursor and budgets independently.

```bash
.venv/bin/python -m experiments.inspect_run "$FITS"
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.inspect_run "$OUTPUT" --evaluate "$FITS"
```

## Trajectory audit · 151–155

- **Learned operations.** [Six soft gates](write-gate.md) failed exact recall. [Hard writes](keyed-writes.md) learned from raw targets worked with two keys. A [reused comparator](reuse-policy.md) then made the read decision with no further training, including refusals. It missed a duplicate world. [Longer literal streams](label-stream.md) worked under the same frozen weights, tied by equality.
- **Learned control.** The new imitation baseline chooses inspection and stopping times. The evaluator still supplies the observation product, episode boundaries, inspection budget, action semantics and answer format. The 33-weight rule and this recurrent policy are separate checkpoints. Neither supersedes the flagship.
- **Architecture decision.** Retain imitation as the timing reference. Do not scale this predictive auxiliary on the assumption that it helps control. Test whether an identical checkpoint can select useful evidence and withhold a decision when the second observation is unavailable. Use tasks whose observations support that distinction. Keep the forecast and control claims separate.
