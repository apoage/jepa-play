# Round 96 · Branch identity before a goal is supplied

**The linear readout failed to transfer to the longer delay in all six fits.** At the familiar delay it met the same thresholds in all six. This leaves both forgetting and a change of state representation possible.

## Protocol fixed before scoring

Unlike [future choice](future-choice.md), the controller never receives a goal. In each J500 offline complete world replace the goal vector with zeros before reset. Python forces a walk through the two previews and one or three intervening observations to a shared fork. Starting from two copies there, take the left or right branch and walk two further steps. The target is the observed left destination vector minus the observed right destination vector. This is also the difference of the original previews. Simply storing both previews solves the task. The harness supplies both interventions and the readout training targets. No policy learning, late query or autonomous search was tested.

Use each device's own frozen J500 checkpoints 2901–2903 with live feedback, aligned FP32 highest. Fit a separate linear ridge map per fit on fork states for both orders of 512 identities at delay one, seeds 535000–535511. Center inputs and targets using training means and add 0.001 to the diagonal of the unnormalized Gram matrix. Test both orders on 256 new identities, seeds 536000–536255, at delays one and three.

Require every fit at delay three to reach mean cosine at least 0.15 and at least 192 strict pairs, beating the one-identity cyclic shift by at least 26 pairs. Both predicted contrasts must have positive dot product with their own targets. Swapping the previews negates the target while preserving the fork frame, so reset or current-frame input alone cannot pass a pair. The shifted control need not have a fixed chance rate because predictions within a pair may be correlated.

| Fit | Delay 1 pairs / shifted | Mean cosine | Delay 3 pairs / shifted | Mean cosine |
|---|---:|---:|---:|---:|
| RTX 2901 | 197 / 46 | .1863 | 13 / 9 | .0077 |
| RTX 2902 | 194 / 49 | .1937 | 54 / 18 | .0348 |
| RTX 2903 | 212 / 51 | .1967 | 13 / 8 | .0109 |
| CMP 2901 | 201 / 56 | .1866 | 17 / 15 | .0093 |
| CMP 2902 | 196 / 48 | .1940 | 44 / 18 | .0351 |
| CMP 2903 | 211 / 54 | .1993 | 19 / 4 | .0117 |

The lead repeated the ridge solve in float64 on the stored FP32 features. All pair counts and four-decimal cosines agreed. The six fits share evaluation identities.

Run `python -m experiments.late_goal_probe --fit FIT --out OUT` on each matching leased GPU. The output contains readout features and predictions for numerical auditing. No controller weights change.
