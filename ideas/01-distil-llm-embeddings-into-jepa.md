# Distil: train a small JEPA against LLM embeddings

Status (2026-12-31): world-building data, not the goal. "its not much about distilation its about worldbuilding" (owner, 21 December 2026);
"producing small jepa model distiled from llm was and was not goal" (owner, 29 December 2026). As a mechanism this was superseded by
[12](12-a-knot-of-thinking-paths.md) and [13](13-trading-space-for-time.md). See [the spine](00-spine.md).

**Question.** A JEPA normally predicts its own encoder's embedding of a masked or future view. What if the target is a frozen
text model's embedding of a caption instead? Does the vision latent become linearly readable by the language model?

**Why it might work.** The Platonic Representation Hypothesis says separately trained models converge on the same representation
when their training pairs are two views of one scene (`2405.07987`, proved for JEPAs in `2610.39302`, contested in `2611.16182`).
VL-JEPA (`2512.10942`) already predicts continuous text embeddings instead of tokens. TC-JEPA (`2605.03245`) uses captions to
reduce prediction uncertainty. Nobody on the reading list reports *vision-JEPA-to-text-embedding* distillation with a probe as the read-out.

**Smallest test (one afternoon, one 3090).**
- Encoder: ViT-Tiny, random init, about 5-6M parameters. The same class SADL was tested on.
- Data: a captioned image set that is already local or trivially mirrored (COCO val, or a 50-100k subset of CC3M). Start with 20k pairs.
- Teacher: a frozen sentence/text embedding model small enough to hold beside the encoder (a 100-400M embedding model). Its
  embedding of the caption is the target vector.
- Loss: L1 or smooth-L1 between projected image embedding and caption embedding, plus SIGReg on the image embeddings so they do not collapse.
- Control A: same run, teacher = a frozen vision encoder (I-JEPA style). Control B: same run, targets shuffled across captions.

**Metric.**
- Retrieval: image -> nearest caption among 1,000 held-out, recall@1/@5. Must beat Control B clearly.
- Linear probe: fit a linear map from the JEPA latent to the teacher embedding on held-out data; report R^2.
- Collapse check: effective rank of the latent covariance over a batch, logged every 100 steps. If it drops toward 1, it collapsed.
- Train time and peak VRAM.

**What would falsify it.** Retrieval recall@1 within noise of Control B, or effective rank collapsing under SIGReg at this scale.

**What it would show.** That "train a JEPA by an LLM" is a distillation recipe that needs no pixels reconstructed and no generative
decoder. It is the first half of the owner's idea; the language decoder (see `02-speak.md`) is the second half.

**Notes to check before coding.**
- Does the teacher embedding need to be the *last-layer mean pooled* state, or does a mid layer transfer better? One run each.
- BatchNorm in the projector hid collapse in SADL. Use LayerNorm in the projector here and regularise the encoder output directly.
