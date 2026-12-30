# Round 194 · A learned return path across two coordinate systems

A frozen [relative reader](relative-reader.md) with a new linear interface followed **1,019, 1,018 and 1,018 of 1,024** fresh four-link chains. Its next query came from the predicted representation of a mixture of returned values. Identity initialization, shuffled training and disabling feedback each solved zero complete four-link chains. Training on the coordinates directly worked about as well as predicting the latent. **Twelve unsupported answers and twelve timeouts** across the predictive fits rule out a reliability pass.

| Interface | Correct / 9,216 by fit | Complete four-link / 1,024 by fit | Unsupported total | Timeouts total |
|---|---|---|---:|---:|
| Original hard feedback on aligned data | 9,195 / 9,165 / 9,186 | 1,021 / 1,018 / 1,015 | 13 | 13 |
| Soft feedback with known inverse | 9,194 / 9,164 / 9,183 | 1,020 / 1,018 / 1,013 | 14 | 13 |
| Untrained identity | 5,107 / 5,099 / 5,112 | 0 / 0 / 0 | 36 | 4 |
| Shuffled targets | 5,107 / 5,101 / 5,115 | 0 / 0 / 0 | 18 | 5 |
| Direct coordinate supervision | 9,193 / 9,162 / 9,184 | 1,020 / 1,018 / 1,014 | 14 | 13 |
| Latent prediction | 9,189 / 9,165 / 9,192 | 1,019 / 1,018 / 1,018 | 12 | 12 |

Fits 11 to 13 share test cases. The latent fits met the routing requirement of 95% four-link success, 25 points over all three negative controls and at most one point of aggregate loss from the aligned reference. They passed 30, 27 and 31 of the 36 safety cells. We required at least 99% exact trajectories with no wrong answers or timeouts in each cell. The five-point superiority requirement over direct supervision failed. Every arm reached 64/64 literal groups on both splits, including controls that cannot follow a chain. Those trials end before the new interface can affect the decision.

## Who computes what?

The simulator rotates every returned value by a fixed orthogonal transformation. The same 4,403 frozen weights choose the row, the attention distribution and the action, with an explicit type bit. On FOLLOW a learned 32 by 32 matrix maps the attention-weighted foreign vector into the reader's input coordinates. The frozen encoder produces the next latent query. The active system now has 5,427 parameters, of which 1,024 were trained here. There is no target, live teacher or answer pointer in that update. ANSWER is scored by selected row. The protocol does not require decoding the final value or initiating an external call. The fixed inverse is a privileged reference. This is supervised regression on single steps. Learning a single fixed coordinate change from paired examples is a narrower capability than adapting to a new code during inference.

## Reproduce

Use the three frozen predictive fits from round 193 in NEW. The stages that fit and score require an exclusive GPU lease and highest FP32 matmul precision. Freeze and verify the nine matrices in OUT/fit before scoring.

```bash
JAX_PLATFORMS=cpu python -m experiments.foreign_reply check NEW OUT
python -m experiments.foreign_reply fit NEW OUT
python -m experiments.foreign_reply test NEW OUT
```

Generate the orthogonal basis by QR of a Gaussian matrix in FP64 with seed 976000, then cast to FP32. Fit on the 510 FOLLOW cases from 2,048 new single-step six-row tables, seed 976001. Reuse an identity start, Adam at 0.003, batch 64 and 1,500 updates with the fit seed for each objective. Predict either the frozen encoding of the next key, its raw coordinates or the encoding shifted by one batch position. Test the same design as round 193 using seed 976100 plus table size. An independent action and pointer replay matched the 798 score cells including both literal panels.
