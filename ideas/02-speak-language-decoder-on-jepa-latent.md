# Speak: a language decoder on a frozen JEPA latent

Status (2026-12-31): a standing requirement, not a later phase. Partly built on 2026-12-23: a mouth that says and draws from one frozen
vector ([result](../notes/results/tiny-mouth.md)). The per-segment visual stream runs with text supplied by the host (tree E1).
See [the spine](00-spine.md).

**Question.** Wire a JEPA's latent into a small language decoder, the way a vision encoder is wired into an LLM through a
projector and a few tokens. Can it describe what the latent saw?

**Why it might work.** LLaVA-style models train only a projector and the LM on caption data with the vision encoder frozen.
The JEPA latent is a masked/future predictor's representation, so it should carry *what is where and what happens next*, not
just appearance. Decoding JEPAs in Ultrasound (`2612.18609`) shows pixels can be read back out of a JEPA latent, so the
information survives. D-JEPA (`2609.33110`) makes decoders swappable by design.

**Architecture (smallest version).**
```
frames (T=8, 224px) -> frozen JEPA encoder -> latent tokens (N x D)
                                              |-> 2-layer MLP projector -> K soft tokens
small LM decoder (0.5-1.5B, frozen or LoRA) <-+
```
- Start from the 0.5B end. A 0.5B model in bf16 is about 1 GB, and a 1.5B is about 3 GB. Both fit next to a small JEPA on the 3090.
- Train the projector first with everything frozen, then unfreeze with LoRA. This is the standard LLaVA recipe and it is the cheapest path.

**Data.** Captioned short clips or single frames. Start with images (COCO), then video with narrations (a 20-50k clip subset).
Captions can come from a VLM offline if the set is not captioned; that is "train JEPA by LLM" in its simplest form.

**Metric.**
- CIDEr / BLEU-4 / METEOR on a held-out caption set, next to (a) the same LM with no visual input and (b) a CLIP-ViT-B encoder
  wired the same way. The comparison against (b) is the real result: does a JEPA latent caption as well as a contrastive one?
- Per-step latency and peak VRAM.

**What would falsify it.** The JEPA-equipped decoder scoring no better than the no-vision baseline, or clearly below CLIP.

**Dependency.** Does not need `01-distil` to succeed. It uses whatever JEPA encoder is best available frozen (LeWorldModel's
15M encoder, or a ViT-S V-JEPA), so it can run in parallel with `01`.

**Audio path (optional).** Pocket-TTS (Czech and English, with voice states) is on ScratchPad. Text out -> Pocket-TTS gives a
JEPA that literally speaks, as a demo. Not a research result, just the demo for the family.
