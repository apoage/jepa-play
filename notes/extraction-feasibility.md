# J540 · LLM Extraction Feasibility Audit

**Scouting only.** No training or task scoring. The lead independently checked the dimensions, norms, row uniqueness, coverage and shared token counts.

## 1. Local Frozen Export Audit (`.data/glimmer-tokens`)

Inspected read-only via `numpy.load(..., allow_pickle=False)` and Python JSON parsing.
Only permitted files were accessed: `pieces.npz`, `pieces.json`, `names.json`, `pairs.json`.
No raw token strings, entity names, or pair strings are reproduced here.

| File | Structure / Keys | Shapes / Dtype | Summary |
|---|---|---|---|
| `pieces.npz` | `['ids', 'vectors']` | `ids`: `(1484,)` `int64`; `vectors`: `(1484, 6656)` `float32` | All vectors finite; 0 zero-norm rows; 0 exact duplicate rows; norms min `5.112154`, median `5.135155`, max `5.463015`. |
| `pieces.json` | `dict` (371 entries) | Values are lists of token-id lists | 4–8 surface forms per entry (`single_form=0`, `multi_form=371`); first-form length 1–4 tokens (`single_tok=249`, `multi_tok=122`). |
| `names.json` | `list` of `str` | len `371` | 371/371 unique; 371/371 present as keys in `pieces.json`. |
| `pairs.json` | `list` of `str` | len `516` | 516/516 unique; all 516 contain `:` and space delimiters; 0/516 exact matches in `names.json` (formatted pair strings, not bare names). |

### Coverage, Aliases, and Leakage Checks

- **Indexed coverage:** `pieces.json` references 1,484 unique token IDs (`min=45`, `max=198815`). `missing_from_npz=0`, `unused_in_npz=0`. Exact 1:1 coverage between `pieces.json` and `pieces.npz`.
- **Duplicated aliases:** 371/371 unique exact-sequence-set signatures, 371/371 unique first-form sequences, 0 case-folded key collisions, and 0 form sequences shared across more than one entry.
- **Subword overlap:** 353/1,484 individual token IDs are shared across multiple entries (max 28 entries sharing a single token ID). Multi-token entries therefore share subword geometry even when entity names are disjoint.
- **Provenance & leakage:** `tools/ro02_probe/pieces.py` (25 lines) verifies `requested.json` token IDs against GGUF `tokenizer.ggml.tokens`, then dequantizes `token_embd.weight` rows to `float32`. It stores **no model hash, layer index, quantization type, or timestamp** inside `pieces.npz`. `experiments/multitoken.py` checks disjointness of entity names between `relations` and `relations-fresh` (excluding `"-"`), and asserts exact equality between `pieces[word][0]` and the earlier single-token export. However, subword token IDs are **not** checked for disjointness across splits, so multi-token pooling (`unit(mean(unit(v)))`) can leak subword structure between train and held-out entries.

## 2. Mechanism & Context Review (Ideas 01 / 08 / 09 / 11)

- **Idea 01 (`distil-llm-embeddings-into-jepa.md`):** Tests vision-JEPA distillation to frozen text embeddings with a shuffle control (Control B) and collapse monitoring (effective rank). Warns against BatchNorm hiding collapse.
- **Idea 08 (`map-and-giant.md`):** Separates the compressed *map* from uncompressible *facts*. Baseline is a solved toddler (PCA + ridge regression). Explicitly distinguishes lookup/retrieval from deduction and warns against phrasing leakage.
- **Idea 09 (`the-knot.md`):** Distinguishes two offline roles for an LLM: (1) **teacher** of reusable *transformations* (how internal states change when evidence is added, a relation reverses, or a hypothesis is ruled out) vs (2) **knowledge bank** (frozen token embeddings). Contextual activation trajectories require running the teacher offline; neither role runs the teacher at inference.
- **Idea 11 (`weight-space-programming.md`):** Separates direct authorship, feedback-assisted editing, and gradient training. Proposes comparing random, structured, and authored initializations of a fixed recurrent core under identical data and update budgets.
- **Controller baseline (`notes/results/controller-freeze.md`, J261):** Frozen written controller (`experiments/written_controller.py`) has **15,694 FP32 slots** (62,776 bytes dense), **287 nonzero entries**, and uses the shared interface (`experiments/recurrent_policy.py`). The lead checked a J500 checkpoint separately. Its read head adds 33 slots, giving **15,727** total. The 110 inputs combine 78 observation values and 32 recurrent coordinates. Of 88 hidden rows, the first 64 implement a fixed comparison in [policy_step](../jepa_play/policy_step.py). A new initialization must leave these rows intact for the same controller comparison. Opaque random identities have no natural correspondence to lexical meanings. A grounding interface is a prerequisite.

## 3. Smallest Falsifiable Test & Budget-Matched Controls

To test whether frozen LLM geometry improves a fixed-size (e.g., 15,694-slot) recurrent core's learning efficiency **without adding deployed parameters**, separate four claims that are easily conflated:

1. **Semantics (surface/type alignment):** Can the model separate entity classes (e.g., city vs adjective) from frozen embeddings? *Not reasoning.*
2. **Facts (static lookup):** Can a linear/ridge map or prototype pool recover a paired entity? *Not reasoning.*
3. **Transformations (relational delta):** Given paired inputs $(x, x')$ differing by one operation (e.g., negate, reverse, add evidence, drop branch), does the teacher's $\Delta h = h(x') - h(x)$ transfer better than raw $h(x)$?
4. **Autonomous reasoning:** On paired worlds differing by one consequential edge (immediate, return/backtrack, and missing-evidence abstention), does initializing or distilling the fixed-size core improve sample efficiency and held-out pair accuracy *with teacher and retrieval disconnected*?

### Budget-Matched Control Matrix

All arms must share identical deployed parameter count, forward equations, optimizer, update budget, and autonomous action budget:

| Arm | Initialization / Target | What it tests |
|---|---|---|
| Random | Standard random init | Lower bound / learning from scratch |
| Structured | Orthogonal / identity-biased init | Generic dynamical prior without LLM |
| Authored | Authored initial values, same training mask | Hand-written procedural prior (account authorship separately) |
| Semantic | Projection of frozen `token_embd.weight` | Static lexical geometry |
| Shuffle | Same projection with entity-label permutation | Leakage / norm / variance artifact check |
| Matched random | Randomize the left singular vectors of centered projected rows in the mean-zero subspace | Preserve feature covariance while removing identity alignment |
| Matched delta | Offline teacher $\Delta h$ (when captured) | Distinct **transformation** arm |

## 4. Feasibility of a Distinct Transformation Arm

**Not feasible with the current `.data/glimmer-tokens/` export alone.**
The export contains only **uncontextualized `token_embd.weight` rows** (`1484 x 6656`, float32). It has no contextual hidden states, no paired before/after intervention trajectories, no attention/MLP residual deltas, and no decision-state transitions. A relation fitted to static embeddings could still generalize. Its success would demonstrate a map learned by the experimenter from embeddings. Evidence of an inherited teacher operation requires access to the relevant weights or contextual activations.

## 5. Missing Offline Captures

To support a genuine transformation arm and clean provenance in a future offline run:

1. **Provenance manifest** alongside any export: model identifier/hash, quantization type, tokenizer hash, layer index, pooling rule, and creation date.
2. **Contextual hidden states** (mid-layer and final-layer, before output head) on paired worlds where a single edge or constraint changes.
3. **Transformation pairs** $(h_{\text{before}}, h_{\text{after}}, a)$ capturing how internal state moves under `inspect`, `save`, `restore`, `reverse`, and `missing-evidence` interventions.
4. **Subword-disjoint splits** (verify both entity-name *and* token-ID disjointness, or hash/report shared subword rate per split).
5. **Deployment accounting** for every adapter and lookup row. A dense 6,656 × 32 projection alone would require 212,992 values. Keep it offline and charge the compressed representation to whichever component stores it.

The token audit used only the four files above. It cannot certify tokenizer provenance or model identity. No weights or exported rows are included in this note.

## 6. Glimmer operator access on 27 December 2026

The J567 follow-up checked the [existing RO02 extraction script](../tools/ro02_probe/run.sh) and the [benchmark record](results/glimmer.md). The Q4_K model directory is still on RO02. The old script fetched the GGUF reader at llama.cpp revision `b3c478156041f545dc4f36a036e1a283ccac62b2` inside temporary scratch. The reader did not persist in the project directories checked. Python could not locate `gguf` in the checked system environments and the remote shell could not locate a llama.cpp CLI, embedding executable or server on PATH.

For a reproducible offline export of attention or feed-forward weights we need access to a compatible, pinned GGUF reader and dequantizer. Confirm the file digest, tensor names, per-tensor types, dimensions and normalization before selecting any block. Existing token rows, final embeddings and completions cannot reconstruct a block. Keep this arm unavailable under the existing-library constraint. No new dependency was installed.

The local [MiniLM access check](results/layer-capture.md) uses a separate JAX model. It does not provide Glimmer activations. A useful teacher must first show the proposed behavior in a test with a simpler baseline. See the [transfer reading](papers/answer-containment.md).
