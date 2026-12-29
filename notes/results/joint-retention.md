# One controller handles missing replies and selective verification

Round 161 combined two previously separate tests. For each of three training seeds, a single frozen six-action policy passed all 64 groups at delays 1, 2 and 4. Each group required all 12 variants across nine corroboration modes and three primary omission modes. The previous corroboration policy retained the original modes but attempted an invalid verification on omissions, leaving zero complete groups. Resetting state or hiding replies broke the joint task.

The controller learns when to inspect, verify, answer or refuse. Python supplies the interface, timing, vector stores, reliability magnitude, demonstrations, grading and text labels. An authored threshold matched every policy trace, including the failures. When a trusted-looking reply was silently flipped, each policy failed all 2,304 stress cases. **This controller cannot recognize unmarked corruption.**

| Arm | Joint groups at delay 4 for seeds 11, 12, 13 |
|---|---|
| Policy | 64, 64, 64 |
| Auxiliary predictive loss | 57, 48, 44 |
| Previous policy | 0, 0, 0 |

The policy gate required at least 58 groups per delay and seed, a 20-group lead over reset and blind controls, and zero unsupported answers or false refusals in the primary modes. The predictive arm failed to improve over both controls. No teacher inference is required. The policy uses 12,808 active parameters and the training bundle stores 18,540 parameters excluding losses.

## Replay

Train with the existing GPU lease using `python -m experiments.joint_retention_fit FITS --seed 11` in a fresh existing directory and repeat with 12 and 13. Training used 128 worlds starting at 816000, delays 1 and 2, 2,000 Adam updates at 0.001, batch 64, FP32 highest. Use `python -m experiments.joint_retention_eval FITS REFERENCE OUTPUT` with the original round 159 policy directory and fresh output. Development world 11 preceded worlds 816500 through 816563.

Run `python -m experiments.joint_demo FITS --mode offline` to see the action stream and visual count. The renderer waits for terminal text, then drains the ordered latent tiles. All 39 development replays across 13 modes and three fits preserved segment identity. This tests blocking and coverage on the first trajectory of each batch. It does not measure production latency.
