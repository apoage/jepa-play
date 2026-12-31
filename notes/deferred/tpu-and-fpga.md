# Knot on Google TPUs and FPGAs

Deferred until we have a reproducible local recipe and a frozen reference checkpoint.

## Google TPU research time

Consider applying to [Google TPU Research Cloud](https://sites.research.google/trc/faq/)
for a short JAX run. Check current availability, terms and ancillary cloud costs first.

- Establish a local baseline on Terminus and RO02. Measure whether teacher-derived
  initialization improves sample efficiency and held-out control over random,
  structured and shuffled controls at equal parameter and training budgets.
- Pick a scaling question that exceeds local capacity. Estimate accelerator hours
  from measured throughput, including compilation, evaluation and checkpoint time.
- Prepare a single-host TPU smoke test, verify restart and export, then compare
  decisions and recurrent trajectories against the local FP32 reference.
- Include public code, checkpoints, negative findings and the decision that the
  requested compute would inform. Model sizes are hypotheses, not requirements.

## FPGA inference

Start with [Knot-GRC-16K](https://huggingface.co/apoage/Knot-GRC-16K).
Its 15,727 FP32 entries occupy 62,908 bytes before container overhead.
Budget separately for state, intermediate buffers, arithmetic and I/O.

- Freeze input traces and record FP32 states, action margins and stopping decisions.
- Simulate reduced precision before choosing hardware. Measure first divergence,
  long-rollout drift, unsupported answers and task success, including missing memory.
- Compare mixed precision and direct low-precision construction if rounding fails.
- Prototype one recurrent step and then a closed loop. Report on-chip memory,
  latency and energy per decision. Document host responsibilities explicitly.
  Keep action selection and stopping inside the core.
