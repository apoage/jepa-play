# Can we resume an offline teacher from an intermediate state?

**Yes for the cached MiniLM proxy.** This is an access check only. Muse Glimmer 1.5, EmbeddingGemma 2 and MiniLM have separate weights and runtimes. The [Glimmer export](../extraction-feasibility.md) contains static rows. This run used the existing JAX path for sentence-transformers/all-MiniLM-L6-v2. No operation has been installed in the Knot.

[J558 implementation](../../experiments/layer_capture.py) · [Teacher configuration](../../jepa_play/teachers.py)

On the leased RTX 3090 use the existing teacher GPU environment with offline mode, preallocation disabled, the [teacher settings](../teacher-gpu.md) and `python -m experiments.layer_capture --out NEWDIR`. The loader uses the pinned local revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41, eqx-zoo 0.3.7 and JAX 0.12.2. No sampling. FP32 highest.

The sentence about a red key left of a blue box, its right-side counterpart and an identical repeat gave three stacks with seven boundaries each, including the input embedding and six encoder blocks. Each boundary has 32 padded positions and width 384. Only position 5 changed in the token IDs, with identical masks. The largest absolute state change across the stack was 1.8761. The repeat matched exactly.

Require finite FP32 stacks, nonzero changed-input difference, identical repeat, and max absolute error ≤0.00001 on native final states and masked mean normalized embeddings when resuming from every boundary. Observed maximum error was zero. This uses the original teacher to finish the computation. A causal intervention and a standalone transfer test are still required.
