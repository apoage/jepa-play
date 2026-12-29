# Round 185 · Mamba cue retrieval stopped at calibration

Neither frozen checkpoint reliably recalled a new binding after distractors. Both passed the numerical cross-check. The larger model answered more questions on this probe. Two checkpoints and one prompt format cannot separate model size from other differences.

| FP32 donor | Complete groups / 32 | Correct of two / 128 | Unrestricted top choice / 128 | Relative hidden error | Absolute candidate logit error |
|---|---:|---:|---:|---:|---:|
| 129,135,360 values, 24 layers | 1 | 68 | 6 | 9.70 × 10⁻⁷ | 6.10 × 10⁻⁵ |
| 371,516,416 values, 48 layers | 8 | 91 | 27 | 5.53 × 10⁻⁶ | 9.44 × 10⁻⁵ |

## What the test asks

Each development group has six distinct letter and color assignments. The two queried entries are adjacent, starting at line two or three. Ask each key separately, swap the two answers and ask each key again. A group counts only if the correct continuation has a strictly higher logit on all four questions. There were no ties. The harness selects the two possible single-token answers, holds their order fixed and supplies the final query. Both answers occur equally often. A lookup by key solves all groups. A fixed preference for an answer, a query alone, or choosing a line independently of the query cannot solve one complete group.

We required at least 24 complete groups and 90% individual accuracy before evaluating either held-out split. Development seed 944001. The planned short and long tests use 64 new groups each, lowercase letters and nouns, four or twelve distractors and seeds 944002 and 944003. They remain unscored. No states were selected for intervention, no student received donor parameters and no learning advantage was measured. This leaves [operation transfer](../papers/mamba-trajectory.md) open. Single-token answers alone cannot establish dynamics across generations.

## Reproduction and limits

Use the publisher's [130M revision](https://huggingface.co/state-spaces/mamba-130m-hf/tree/1e76775f628fbf1350fbe4dbb3d971ba64af25a1) or [370M revision](https://huggingface.co/state-spaces/mamba-370m-hf/tree/b519127f5bfaaa1c27dd938dad051ec360972b23) in separate private directories. For each, save its revision metadata as a JSON object with a `files` mapping keyed by filename. Each entry needs byte `size` and Git `blobId`, plus `lfs.sha256` for the weights. This information is available from the publisher's model API for that revision with file metadata enabled. No weights or third-party implementations are distributed. The conversion metadata lacks an explicit license field. Keep redistribution and release separate.

Run `python -m experiments.mamba_cue ROOT PIN_JSON NEW_OUTPUT` on one leased GPU with JAX, NumPy, safetensors and tokenizers. The reader validates the config, tensor shapes, tied embedding and file digests. It uses the intermediate width matching the tensors (2,048 on the larger model). It encodes each native prompt without extra tokens, checks exact answer boundaries and resets all recurrent states for each example. FP32 highest, batch 16. The first batch repeated exactly. On the first two development prompts, a time-major NumPy implementation was compared with the full JAX scan. Maximum relative hidden error had to stay below 0.001 and candidate logit error below 0.005. This checks two implementations of the recurrence, both written for this study. Agreement with the publisher's runtime remains untested. A separate local check parsed the saved token sequences and reconstructed every expected answer and count.

An independently written blind checker reproduced the scores from the decoded inputs. Reversing the option IDs and scores together left every count unchanged. The alternatives were never in the prompt as a multiple-choice list. The forced-choice gate alone would still allow out-of-set predictions, which is why the unrestricted counts matter.
