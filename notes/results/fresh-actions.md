# J256. Gate A transfer and training of written first-action rule on fresh worlds

**Primary verdict (authored transfer):** PASS
**Arm verdicts:** authored=True, hard_ref=True, plain_trained=False, authored_trained=True

Fresh paired seeds 298, 299, 300 (held-out `original` and `merged` graphs, 512 each, all 12 goals, `h = 4`). One unchanged `tr.train_seed(seed)` router per seed, frozen before fitting plain and authored-start `av.train_head` with shared inputs/batches. All fits frozen before any test generation.

> **Disclosure:** `tr.train_seed` learns routing; scalar supervision is ordinary BCE, not JEPA. Exact depth, max pooling, action interface, and recurrence are supplied. No autonomous planning claim. Hard conjunction is simpler.

## Per-Seed, Per-Variant Results

| Seed | Variant | Arm | ExactSet | ReachValid | UnreachAcc | F0 Acc | F1 Acc | Untrained | h=1 | Pass |
|---:|:---|:---|---:|---:|---:|---:|---:|---:|---:|:---:|
| 298 | original | authored | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 28.37% | 20.88% | True |
| 298 | original | hard_ref | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 28.37% | 20.88% | True |
| 298 | original | plain_trained | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 28.37% | 20.88% | True |
| 298 | original | authored_trained | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 28.37% | 20.88% | True |
| 298 | merged | authored | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 32.42% | 37.55% | True |
| 298 | merged | hard_ref | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 32.42% | 37.55% | True |
| 298 | merged | plain_trained | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 32.42% | 37.55% | True |
| 298 | merged | authored_trained | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 32.42% | 37.55% | True |
| 299 | original | authored | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 29.70% | 20.41% | True |
| 299 | original | hard_ref | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 29.70% | 20.41% | True |
| 299 | original | plain_trained | 20.80% | 0.00% | 0.00% | 0.00% | 0.00% | 29.70% | 20.80% | False |
| 299 | original | authored_trained | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 29.70% | 20.41% | True |
| 299 | merged | authored | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 32.86% | 37.84% | True |
| 299 | merged | hard_ref | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 32.86% | 37.84% | True |
| 299 | merged | plain_trained | 37.86% | 0.00% | 0.00% | 0.00% | 0.00% | 32.86% | 37.86% | False |
| 299 | merged | authored_trained | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 32.86% | 37.84% | True |
| 300 | original | authored | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 19.42% | 20.38% | True |
| 300 | original | hard_ref | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 19.42% | 20.38% | True |
| 300 | original | plain_trained | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 19.42% | 20.38% | True |
| 300 | original | authored_trained | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 19.42% | 20.38% | True |
| 300 | merged | authored | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 37.60% | 38.25% | True |
| 300 | merged | hard_ref | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 37.60% | 38.25% | True |
| 300 | merged | plain_trained | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 37.60% | 38.25% | True |
| 300 | merged | authored_trained | 100.00% | 100.00% | 0.00% | 100.00% | 100.00% | 37.60% | 38.25% | True |

## Disagreements vs Hard Reference & Paired Training Changes

| Seed | Variant | Arm vs Hard (Set/Choice) | Authored -> Authored-Trained (Set/Choice) | Shared Inputs |
|---:|:---|:---|:---|:---:|
| 298 | original | auth=0/0, plain=0/0, auth_tr=0/0 | 0/0 | True |
| 298 | merged | auth=0/0, plain=0/0, auth_tr=0/0 | 0/0 | True |
| 299 | original | auth=0/0, plain=4866/4866, auth_tr=0/0 | 0/0 | True |
| 299 | merged | auth=0/0, plain=3818/3818, auth_tr=0/0 | 0/0 | True |
| 300 | original | auth=0/0, plain=0/0, auth_tr=0/0 | 0/0 | True |
| 300 | merged | auth=0/0, plain=0/0, auth_tr=0/0 | 0/0 | True |

## Replication and decision

The [initial run](fresh-actions.json) and [repeat](fresh-actions-repeat.json)
gave the same verdict for every arm on every seed and graph type. The written
head, hard conjunction and trained copy each recovered every valid first-action
set across 36,864 queries per run. Ordinary training succeeded on seeds 298 and
300. On 299 it abstained on all 12,288 queries, including 8,684 with a solution.
The same graph supplies 12 correlated goals. Both runs use the same seeds.

The construction establishes that the prescribed recurrence can represent this
decision on these worlds. Training preserved the written rule's decisions here.
The observed failures from ordinary starts are consistent with a fitting
problem. Three seeds cannot establish why optimization fails or how often.
Use hard conjunction as the simpler reference. Move to testing which operations
a recurrent policy chooses and when it stops. No arm here controlled the loop.

A follow-up initialization check with JAX and jaxlib 0.12.2 on the local
RTX 3090 reproduced the plain head's initial fingerprints for all three seeds
in both reports. Regenerating the same FP32 tensors on CPU changed at least
one entry per seed. The largest absolute difference for each seed was
5.96 × 10⁻⁸. This check does not establish a cause for training instability.
