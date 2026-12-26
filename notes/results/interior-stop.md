# J276 Interior Stop

- Status: `PASS`
- Fit seeds: `[1801, 1802, 1803]` | World seed offset: `+300`
- Groups per seed: `32` (8 episodes per group)

| Seed | Arm | All-8 | Dual L | Dual R | Int Pair L | Int Pair R | Status |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| 1801 | `script` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | - |
| 1801 | `aligned_goal_fixed` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | - |
| 1801 | `authored` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | - |
| 1801 | `aligned` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | PASS |
| 1801 | `ordinary` | 0.000 | 0.219 | 0.000 | 0.031 | 0.000 | - |
| 1801 | `scrambled` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | - |
| 1802 | `script` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | - |
| 1802 | `aligned_goal_fixed` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | - |
| 1802 | `authored` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | - |
| 1802 | `aligned` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | PASS |
| 1802 | `ordinary` | 0.000 | 0.188 | 0.000 | 0.000 | 0.000 | - |
| 1802 | `scrambled` | 0.000 | 0.031 | 0.000 | 0.000 | 0.000 | - |
| 1803 | `script` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | - |
| 1803 | `aligned_goal_fixed` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | - |
| 1803 | `authored` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | - |
| 1803 | `aligned` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | PASS |
| 1803 | `ordinary` | 0.000 | 0.188 | 0.000 | 0.000 | 0.000 | - |
| 1803 | `scrambled` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | - |

The frozen [J273 controller](comparison-features.md) answered or abstained
correctly in all 768 aligned episodes across 96 graphs. The unit is a graph.
Each of three fits saw its own 32 fresh graphs, with both branches tested
at depths two and four, each reachable and with the incoming edge hidden.
On complete graphs, the second node still has a successor. Only the goal
changes between stopping there and continuing to the leaf.

Before scoring we required at least 90% per fit for all eight together,
both complete targets on each side and both interior cases on each side.
The script had to solve everything. Substituting the leaf goal in complete
observations while keeping scoring unchanged had to produce identical action
sequences and zero dual successes. Both controls passed on every block.
The authored policy also solved everything. Ordinary and scrambled fits
never solved a whole graph. See [condition metrics](interior-stop.json)
for errors, costs and margins.

Reproduce with frozen J273 checkpoints and manifest in DATA_DIR. The
runner verifies them before generating graphs. No fitting or adaptation.
Both independent J273 runs gave identical CPU reports and all 18
decompressed trace files matched. Traces are written under DATA_DIR.

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m experiments.interior_stop --data-dir "$DATA_DIR" --out-json report.json --out-md table.md
```

## Five-round trajectory audit · 15 research rounds since J254

J272 made a recurrent step reusable. J271 located behavior failures and
J274 attached asynchronous visual expression to operation states. J273
showed imitation could use an engineered comparison. J276 now rules out
a simple explanation that the policy always stops at a leaf.

The policy chooses each action. The environment supplies a cursor,
bookmark, exact goal vector and movement semantics. Of 15,694 FP32 entries,
7,104 implement fixed features and 8,590 were trainable. A scripted
traversal with an equality check suffices. Goal-sensitive stopping
leaves adaptive search order, predictive learning and selective retrieval
unresolved. Next require the same controller to choose whether to seek
information when a fixed traversal cannot meet the budget.

## Verification details

A separate CPU scorer on RO02 reconstructed cursor position, bookmark,
missing-edge evidence and terminal decisions from synthetic action logs.
It agreed on all 4,608 episodes across 39,897 operations. This checks
scoring only. The cross-family review checked development cases, gate
arithmetic and observation isolation. The lead ran the checkpoints.
Margins average episode means of the top-two logit gap. The inherited
premature-stop flag includes unsupported abstentions as well as wrong
answers. False abstentions on complete graphs can overlap that count.
