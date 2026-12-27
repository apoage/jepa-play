# Does an ambiguous noun gain more than its cue supplies?

**Reject this teacher target.** The final MiniLM noun state matched both contexts for 11 of 12 nouns. Direct comparison of the input cue vectors solved 10. One additional group falls short of the required three.

[J569 experiment](../../experiments/sense_operation.py) · [Offline teacher and version](layer-capture.md) · [Transfer controls](../papers/answer-containment.md)

## Fixed design

For each noun, four short phrases use the same noun with different cues. For example, “bank” appears with money, cash, river and shore. For each of two queries, Python supplies two candidate anchors. The query noun vector must be strictly closer by cosine to its corresponding anchor noun vector than to the other one. Both queries must pass. Group membership and the template are authored. There is no fitting, sampling or new holdout.

Require ≥9/12 at the final layer, ≥3 more than each control, native parity within 0.00001 and exact repeated states. The first control resets the noun to its initial vector after every block. Ties are guaranteed by construction. The stronger control compares just the cue spans at the embedding layer, which includes position and token information. The loader checks noun identity and distinct cue tokens across each group.

## Results and limits

The initial noun and reset controls solved zero groups. Every contextual layer solved 11. Layers one through five missed “pitch” and the final layer missed “club”. The direct cue control missed “mouse” and “seal”. Thus the final representation gained two groups and lost one relative to the cue. Native final hidden states matched exactly on real tokens. Repeating the first phrase per group produced zero difference. Independent float64 scoring of the archived vectors confirmed every group count.

Run `python -m experiments.sense_operation --out NEWDIR` under the same leased RTX and offline MiniLM environment as the capture check. Model computation uses FP32 highest, cosine scoring uses float64. A complete failed report returns exit 1.

This measures context sensitivity in one encoder. No transformation was transferred to a controller. Park these similarity tests. A stronger claim needs a donor operation whose effect survives changes to the task and answer identity.
