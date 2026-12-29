# Round 133 · A correction that disappears

**The frozen compact challenger failed to act on a transient goal.** It made no branch inspection in 1,536 pulse episodes per device. The result also holds when the brief signal confirms the original goal. This test cannot isolate failure to revise from a more basic failure to act after the signal disappears.

Use [the live task](../../experiments/goal_pulse.py) with the five frozen inputs from [round 131](visible-bridge.md) and no correction matrix. J678 wide uses 36,539 active values, 71 state coordinates and no teacher. The simulator supplies previews, goal timing and an offline complete graph. The policy chooses all actions. The final goal determines scoring. Only the encoded goal changes. Show the initial goal on decisions 0 and 1, then confirm or replace it on decision 2. Hide it thereafter for pulse, keep it for sustained, or omit it from decision 2 for erased. The earliest possible fork is decision 4 or 6. No clock forces a branch.

Run development seed 11, then 691000–691031 with fits 2901–2903, both orders, final goals and delays 1 and 3. [Replay](../../experiments/pulse_score.py) checks paired prefixes and erased action identity. A strict group requires correct first fork and eventual success across both orders, both goals and both confirmation and replacement at one seed, delay and fit.

| Signal | Correct first fork / 1,536 | Confirmation success / 768 | Replacement success / 768 | Strict / 192 |
|---|---:|---:|---:|---:|
| Sustained | 1,030 | 744 | 267 | 23 |
| Pulse | 0 | 0 | 0 | 0 |
| Erased | 0 | 0 | 0 | 0 |

The local RTX 3090 and RO02 CMP 170HX matched these counts. Six sustained replacement traces differed across devices. Pulse produced 1,522 abstentions and 14 unsupported answers. Sustained had one read and one invalid action. Require at least 29/32 pulse groups per fit and delay, 15 more than erased and at most one below sustained. Require no unsupported answers, invalid operations, timeouts or reads on either visible condition. The gate failed. Test an internal goal memory against the simpler last-visible rule before assigning any gain to learned control.
