# No single MiniLM attention head passed the owner-routing screen

**Park this candidate.** None of the 72 heads solved any of the eight calibration groups. The predetermined tie rule chose layer 0, head 0 (zero-based). It solved 0/16 test groups and 64/128 individual test rows. Both controls gave the same counts. There is no positive donor operation to transfer here.

## Question and design

Can the final color query attend more strongly to the person with that color? In “alice has red . bob has blue . who has red ?” Python supplies the two owner positions and the query position. [Cases](../../experiments/binding_cases.py) cross name order, color order and queried color. Winning requires strictly higher scaled attention logits for the correct owner in all eight rows. A position bias cannot win a group. A grammar-specific program could solve the task directly.

Select one head by maximum complete calibration groups, breaking ties by lowest layer then head. Use the first eight name pairs with red and blue for selection. Use the remaining 16 pairs with green and black for testing. All 48 names were single tokens. The content sets are disjoint and the template is shared. Require at least 12 test groups and four more than each control. The controls feed embedding-layer inputs to the chosen projections or permute query coordinates only (NumPy default generator seed 581, shared permutation). At layer zero the embedding control is identical by construction. The all-head tie makes this a failed selection screen. The selected test score cannot characterize the other heads.

## Verification and limits

Run `python -m experiments.binding_run --out NEWDIR` with the [offline pinned encoder](layer-capture.md) on the leased RTX 3090, FP32 highest. Exit 1 with a complete report means the gate failed. Reconstructed attention matched the native self-attention output exactly across layers (maximum error 0, permitted 0.00001). Independent scoring recovered the correct slot by comparing query and first color token IDs and confirmed the calibration maximum and selected counts.

This tests a direct attention preference. It cannot rule out multi-head or distributed computation. No causal patch, teacher answer, training or Knot transfer was tested. Keep MiniLM separate from Glimmer.
