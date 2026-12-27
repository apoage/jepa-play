# Round 94 · Choosing how much evidence to collect

**Two of six fits passed. The all-fit gate failed.** Seed 2901 on both machines learned to vary inspection depth and beat the best fixed depth at every price. The other seeds failed to reproduce that advantage consistently. The strongest evidence is the live comparison with the fixed policy. Resetting the recurrent state made every episode illegal, so that comparison alone cannot isolate evidence tracking from remembering the horizon.

## Protocol frozen before fitting

Use each machine's own three J500 opposite-first controllers. Tune only 48 entries in w1 rows 64–87 and columns 68–69, starting at their original values. This is a separate fit from [channel relocation](channel-replay.md). Use FP32 highest, Adam 0.03, 1,000 full-batch updates, mean seven-way cross entropy on the last valid frame. No shuffle. Supervise each of the 31 binary prefixes once at each training price. Python supplies the optimal labels, including decisions for prefixes the optimal policy would never reach. No reward gradients.

During live play the controller sees price and the latest revealed signed bit, or zero at reset. It chooses among all seven logits without a mask. Only inspection, purchase or abstention are legal. Each inspection costs 0.01 and there are at most four. The environment returns the next bit only after inspection. Buying earns the bag's positive fraction less price. Abstention earns zero. An illegal move ends play at −1. Inspection costs apply throughout.

At each price, average uniformly over all 16 binary worlds. Require every fit to strictly beat the [best fixed depth](inspection-value.md), use at least two stopping depths and make zero illegal moves. Also require each fit to beat per-action state reset at both additional prices and retain every sampled J511 action and tile. All bit orders occur in training. Each new price preserves the optimal action sets for all 31 prefixes relative to the corresponding training price. This tests changed inputs within a learned strategy.

## Mean utility by price

The prefix column counts correct argmax decisions out of 62 training examples. The last column counts illegal episodes across all four prices. Values are rounded.

| Fit | Prefix | 7/16 train | 9/16 train | 13/32 new | 19/32 new | Illegal |
|---|---:|---:|---:|---:|---:|---:|
| Best fixed | — | .096719 | .034219 | .118203 | .024453 | 0 |
| RTX 2901 | 60 | .102969 | .040313 | .123203 | .033203 | 0 |
| RTX 2902 | 53 | .088594 | .031250 | .115937 | .019375 | 0 |
| RTX 2903 | 59 | .101719 | .040313 | −.064141 | .023984 | 2 |
| CMP 2901 | 60 | .102969 | .040313 | .124453 | .033203 | 0 |
| CMP 2902 | 52 | .088594 | .031250 | −.042266 | .015625 | 2 |
| CMP 2903 | 59 | .102969 | .037656 | −.125391 | .023984 | 3 |

Every tuned fit used at least two inspection depths per price. All seven illegal episodes occurred at 13/32. The original and reset controls each made illegal moves on all 384 episodes. All 1,440 prior replay episodes and 12,782 segments matched. These are separate device-specific fits and repeated task worlds. No claim of independent task replication, self-discovered strategy or retention of the round 93 evidence probe.

Reproduce under the matching GPU lease using J500 fits and archives and the corresponding J511 trace.

```bash
.venv/bin/python -m experiments.active_probe --fit FIT --archive ARCHIVE --baseline_trace TRACE --out OUT
```

The runner writes training logits and live action records. Reconstruct utility from terminal choice, bag, price and inspection count, then compare to the maximum of inspection_oracle.fixed over depths zero through four. A successful process exit confirms replay parity only.
