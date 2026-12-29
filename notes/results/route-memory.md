# Round 143 · Learning to switch between two recurrent states

The [earlier dual policy](dual-memory.md) switched permanently after a visible change. Here [five learned weights](../../experiments/route_memory.py) replace that rule. A scalar recurrent state uses a bias, its previous value, squared lengths of the current goal and previous register, and their dot product. A tanh update followed by a sigmoid with gain five blends two sets of action logits. The state still has 175 coordinates. There are 36,609 active values. The register, two learned policies and similarity features remain supplied. Only the five routing weights train.

## Protocol

Load dual fit 2902. Use [route_fit.build_batch and fit](../../experiments/route_fit.py) with the original early and late demonstration pairs plus their confirmation and revision variants. Training seeds 640000–640127 give 28,672 rows. Use four shuffled epochs, seed 2902, batch 64, Adam 0.01, FP32 highest, zero initialization and masked action cross-entropy. Fit a separate constant blend with the same budget. At evaluation remove only the learned router’s goal dot product for a third comparison. The simulator supplies the timing and graph.

Use [checkpoint_panel](../../experiments/checkpoint_panel.py) with models routed, constant_route and erased_route. The --router file contains the five values under key router. Keep the learned vector unchanged for erased_route. Run development seed 11, then 732000–732031. Require all absolute [round 140](dual-memory.md) gates, no lost early or late successes against the authored switch, and at least 16 more strict pulse groups than both controls. Report unfamiliar ticks one and three separately.

## Results

**The router failed the control comparison.** On tick two, the trained router passed 64/64 brief groups. Removing the dot product also passed 64, and the constant passed 63. Worse, the first two solved zero sustained groups against 63 for the constant and 64 for the authored policy. The original scorer requires brief performance to be close to or above sustained performance. It does not impose a separate sustained floor.

The router matched all 5,376 ordinary action sequences from the authored dual policy. The constant lost one early success. With a change on tick one the router solved 64 brief and 64 sustained groups. On tick three it solved 62 brief and zero sustained. The authored policy scored 64 in each of those four cells on this sample.

The CMP 170HX and RTX 3090 fits differed by at most 2.91 × 10⁻⁷ per weight. They produced identical action sequences in 6,912 episodes at the original timing. Replication confirms this failure pattern. These results do not show that the learned controller needs the supplied goal similarity. Test both sustained and brief revisions during training and require separate success floors.
