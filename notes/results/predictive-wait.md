# Round 122 · Eight extra observations before choosing

**The 63,824-entry predictor was the smallest tested model to pass after a longer wait.** The 16,094-entry model passed the original test on these worlds but missed the extended gate. The 250,880-entry predictor also passed. Keep width 112 for integration. Test whether varying wait duration in training can protect the smaller model.

## Repeated neutral observations

Use the [round 120](predictive-scaling.md) final checkpoints trained on 128 worlds, without changing weights. For each width and fit 11–13, require the original predictive gate in both conditions on both devices, including action controls and collapse checks. Use 658000–658031, both layouts, orders and goals, base delays 1 and 3. A delay-three sequence ends in a neutral observation. Present it eight additional times with the update mask active. For delay one, add only masked padding. Audits confirmed unchanged targets and metadata, identical prefixes, and zero maximum change in short-delay predictions and classifier logits on each device.

Each column gives strict groups out of 192 for **base delay three only**, summing two layouts and three fits over the same 32 worlds. The RTX 3090 and CMP 170HX produced identical totals. The gate checks individual fits and layouts.

| Width | JEPA match before → after | JEPA choice before → after | Supervised choice before → after |
|---:|---:|---:|---:|
|38|187 → 159|191 → 170|164 → 111|
|112|192 → 175|192 → 183|170 → 52|
|256|192 → 187|192 → 187|173 → 32|

At width 38, the last fit matched only 39 of 64 groups after the wait. The supervised models also deteriorated, especially at larger widths. Their active sizes and objectives differ from JEPA. This experiment measures resilience to a repeated observation. It leaves novel distractors and self-directed waiting unresolved. Python supplies the approach, possible actions, goal comparison and wait duration. No teacher or external memory runs.

## Reproduction

Use a fresh output directory under each GPU lease with the corresponding scaling grid.

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest python -m experiments.long_run --grid .data/scaling --root .data/wait
```
