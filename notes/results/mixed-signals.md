# Round 144 · Learning from brief and sustained corrections

**Keep the flagship unchanged.** Mixing the two signal durations restored sustained corrections, but a fixed blend performed almost as well. The learned switch also broke ordinary behavior.

Repeat [round 143](route-memory.md) with the same frozen dual 2902, five trainable scalars, optimizer, 28,672 examples and 1,792 updates. Substitute [signal_batch.build_batch](../../experiments/signal_batch.py) for route_fit.build_batch. Half the examples remain early and late. Balance the rest across change ticks 1–3 and brief or continuing visibility with seed 735. The model sees the new goal on the change tick in both cases. CMP 170HX and RTX 3090 returned identical learned weights. Keep the separately fitted constant and remove the dot product at inference as controls.

After development seed 11, evaluate seeds 735000–735031 with checkpoint_panel and change_tick 1, 2 and 3. Require at least 29/32 strict groups at each delay for each duration, no safety faults, and a combined lead of 16 groups over each control at every tick. Also require [ordinary retention](dual-memory.md) without a single lost early or late success against the authored dual policy.

| Change tick | Learned brief by delay | Learned sustained by delay | Combined /128 | Without dot product | Constant |
|---|---|---|---:|---:|---:|
| 1 | 32 + 30 | 32 + 31 | 125 | 126 | 124 |
| 2 | 32 + 30 | 31 + 31 | 124 | 98 | 124 |
| 3 | 32 + 31 | 31 + 31 | 125 | 98 | 122 |

No invalid action, timeout, read or unsupported answer occurred in these visible correction conditions. On this same panel the earlier router scored 63 brief and zero sustained at tick two. Removing similarity hurt later revisions, yet the learned blend never beat the constant by more than three groups.

The authored policy solved all 1,792 early and all 1,792 late episodes. Mixed training lost ten early successes and one late success, with five early episodes reporting invalid actions and five timing out. The constant lost 25 successes overall. The test fails both retention and control separation. Move on to testing revision together with retrieval instead of optimizing this timing benchmark.
