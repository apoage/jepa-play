# Does the proxy prefer the true inverse relation?

**Reject pooled MiniLM similarity as a teacher for this operation.** For every query the nearest reversed-order sentence kept the same direction word, changing the meaning. The encoder may contain information that this comparison cannot use.

[J559 probe](../../experiments/inverse_meaning.py) · [Layer access and version](layer-capture.md)

For 16 fixed noun pairs use both noun orders and both directions, giving 64 queries. For “the key is left of the box” compare “the box is right of the key” with “the box is left of the key”. The former preserves the relation. The latter preserves the token multiset, checked by ID. An authored rule that reverses direction when order changes is perfect. Python supplies the two candidates and strict cosine ranking. No fitting or sampling.

Require the final embedding to win all four comparisons for ≥12 pairs, gain ≥4 pairs over the embedding layer, and distinguish a repeated sentence from a direction change on all 16 pairs. Require native pooling parity within 0.00001.

| Measure | Result |
|---|---:|
| Embedding layer inverse | 0/16 |
| Each of six contextual layers, masked mean | 0/16 |
| Final repeat sanity | 16/16 |
| Max final deviation from native embedding | 2.98 × 10⁻⁸ |

The independent float64 calculation on stored FP32 features confirmed zero individual wins at every depth and on native sentence embeddings. Final inverse margins ranged from −0.16661 to −0.04359. This negative concerns the readout and fixed templates. No causal layer swap or Knot transfer was tested.

Use the same offline teacher environment and leased RTX settings as the access check. Run `python -m experiments.inverse_meaning --out NEWDIR`. Exit 1 with a complete failing report is expected. Decline to tune templates or select another depth on these pairs.
