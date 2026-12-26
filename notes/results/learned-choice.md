# J267 Learned Choice Results

- Train seed: `1201`
- Fit seeds: `[1301, 1302, 1303]`
- Deployed params: `15694` (aux discarded: `1248`)

## Decision

**Neither learned initialization passed.** Across twelve fits from Glorot or
orthogonal starts, action accuracy on training histories ranged from 96.7% to
99.6%. Even the best direct-case paired score among these fits was 33/64.
That comparison mixes train versus test, single actions versus pairs and
demonstrations versus autonomous trajectories. It cannot identify the cause.

On four-edge graphs, the joint Glorot policy answered both complete goals on
14, 3 and 8 of 32 graphs respectively. Its detached counterpart got zero each
time. This improvement falls well short of the transfer gate. No auxiliary
met the retention rule. The original authored circuit and script solved every
group. Imitation from authored weights preserved this behavior, while joint
updates from those weights cut overall paired accuracy to 66.4%, 5.5% and
4.7%. A reset drop on a failing arm does not establish useful memory.

**Next decision.** Diagnose the first divergent action on training episodes
before spending new evaluation seeds. Check whether a different choice is
still correct. A saved cursor vector alone need not encode which branch was tried.

## What was measured

The same 15,694-parameter FP32 cell selected one operation per call with a
16-operation cap. The simulator supplied the cursor, bookmark, goal vectors,
outcomes and termination. It executed requests without proposing a route.
No teacher inference, search, store or expression interface was involved.
The goal was to answer at the requested node or abstain after observing the
missing indispensable edge. The script supplied all 1,536 demonstrations.

The [training code](../../experiments/fit_control.py) used 384 Adam updates
at 0.003 in batches of 64. Both arms trained an extra 1,248-parameter affine
head on the next cursor vector after inspection or return, conditioned on the
demonstrated action. Only joint training propagated this loss into the cell.
Forward shapes and update counts match. Backward costs differ. Fresh node
identities can be unpredictable. This tests one fixed observation target and
leaves learned latent prediction open.

Each block pairs a fit seed with fresh evaluation seeds. Each of four groups
contributes 32 independent graphs with two complete/missing pairs each.
The first three groups mirror root edges. Transfer changes the goal on one
four-edge-per-branch graph. Both complete answers must change destinations.
A quartet requires all four episodes correct. Reported overall accuracy
averages paired accuracy over the four groups. Repeats add no new graphs.

Require 90% pair and quartet accuracy per group, 90% both complete on transfer,
20 points over the better fixed side on return and transfer and a 20-point
drop on return pairs when resetting state after restoration. Require all
blocks. Keep joint only if it also gains five points on both overall pairs
and transfer both-complete in every block versus detached. The scripted and
fixed controls must score 100% and 50% pairs respectively, with zero fixed
quartets. All controls passed.

See the [runner](../../experiments/learned_choice.py) for separate fit and
score commands and the [report](learned-choice.json) for training accuracy,
weight changes, fingerprints, margins, operations and failure counts.
Each pair used its assigned order and fresh state. Independent environment
replay on RO02 matched 20,736 episodes and 170,339 operations. Forward call
counts exclude verification. No inference-time parameters were added.
For every group, premature stops equal the sum of accepted wrong answers
and false abstentions. We checked this against the episode logs.

Two separate GPU fits of the full 18-run schedule produced identical
manifests, including all 25 checkpoint fingerprints and the training histories.
Both CPU evaluations matched byte for byte in the JSON report and all 54
decompressed episode logs. The archived report represents one run.
The implementation worker also ran a tiny CPU optimizer fixture on synthetic
data (seed 9901) outside the implementation-only brief. It contributed no
pilot data or weights. A mock replaced that fixture before the pilot.

## Block fit_seed=1301 (quartets=1501, transfer=1601)

- Controls OK: `True`

| Policy | Overall Paired | Return Pair/Q | Transfer Pair/Q | Both-Complete | State Drop | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| scripted | 1.000 | 1.000/1.000 | 1.000/1.000 | 1.000 | - | - |
| fixed_left | 0.500 | 0.500/0.000 | 0.500/0.000 | 0.000 | - | - |
| fixed_right | 0.500 | 0.500/0.000 | 0.500/0.000 | 0.000 | - | - |
| authored | 1.000 | 1.000/1.000 | 1.000/1.000 | 1.000 | - | - |
| untrained_glorot_s1301 | 0.000 | 0.000/0.000 | 0.000/0.000 | 0.000 | - | - |
| untrained_orthogonal_s1301 | 0.000 | 0.000/0.000 | 0.000/0.000 | 0.000 | - | - |
| glorot_joint_s1301 | 0.559 | 0.703/0.625 | 0.562/0.375 | 0.438 | 0.703 | NO |
| glorot_detached_s1301 | 0.312 | 0.406/0.031 | 0.000/0.000 | 0.000 | 0.406 | NO |
| orthogonal_joint_s1301 | 0.418 | 0.562/0.406 | 0.250/0.031 | 0.031 | 0.562 | NO |
| orthogonal_detached_s1301 | 0.387 | 0.516/0.156 | 0.000/0.000 | 0.000 | 0.516 | NO |
| authored_joint_s1301 | 0.664 | 0.969/0.969 | 0.969/0.938 | 0.969 | 0.969 | NO |
| authored_detached_s1301 | 1.000 | 1.000/1.000 | 1.000/1.000 | 1.000 | 1.000 | YES |

## Block fit_seed=1302 (quartets=1502, transfer=1602)

- Controls OK: `True`

| Policy | Overall Paired | Return Pair/Q | Transfer Pair/Q | Both-Complete | State Drop | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| scripted | 1.000 | 1.000/1.000 | 1.000/1.000 | 1.000 | - | - |
| fixed_left | 0.500 | 0.500/0.000 | 0.500/0.000 | 0.000 | - | - |
| fixed_right | 0.500 | 0.500/0.000 | 0.500/0.000 | 0.000 | - | - |
| authored | 1.000 | 1.000/1.000 | 1.000/1.000 | 1.000 | - | - |
| untrained_glorot_s1302 | 0.000 | 0.000/0.000 | 0.000/0.000 | 0.000 | - | - |
| untrained_orthogonal_s1302 | 0.000 | 0.000/0.000 | 0.000/0.000 | 0.000 | - | - |
| glorot_joint_s1302 | 0.398 | 0.453/0.250 | 0.266/0.062 | 0.094 | 0.344 | NO |
| glorot_detached_s1302 | 0.512 | 0.828/0.656 | 0.000/0.000 | 0.000 | 0.828 | NO |
| orthogonal_joint_s1302 | 0.285 | 0.406/0.312 | 0.250/0.062 | 0.062 | 0.406 | NO |
| orthogonal_detached_s1302 | 0.535 | 0.844/0.719 | 0.031/0.000 | 0.031 | 0.844 | NO |
| authored_joint_s1302 | 0.055 | 0.078/0.000 | 0.141/0.000 | 0.000 | 0.078 | NO |
| authored_detached_s1302 | 1.000 | 1.000/1.000 | 1.000/1.000 | 1.000 | 1.000 | YES |

## Block fit_seed=1303 (quartets=1503, transfer=1603)

- Controls OK: `True`

| Policy | Overall Paired | Return Pair/Q | Transfer Pair/Q | Both-Complete | State Drop | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| scripted | 1.000 | 1.000/1.000 | 1.000/1.000 | 1.000 | - | - |
| fixed_left | 0.500 | 0.500/0.000 | 0.500/0.000 | 0.000 | - | - |
| fixed_right | 0.500 | 0.500/0.000 | 0.500/0.000 | 0.000 | - | - |
| authored | 1.000 | 1.000/1.000 | 1.000/1.000 | 1.000 | - | - |
| untrained_glorot_s1303 | 0.000 | 0.000/0.000 | 0.000/0.000 | 0.000 | - | - |
| untrained_orthogonal_s1303 | 0.004 | 0.000/0.000 | 0.000/0.000 | 0.000 | - | - |
| glorot_joint_s1303 | 0.609 | 0.844/0.781 | 0.422/0.156 | 0.250 | 0.844 | NO |
| glorot_detached_s1303 | 0.352 | 0.594/0.375 | 0.000/0.000 | 0.000 | 0.594 | NO |
| orthogonal_joint_s1303 | 0.379 | 0.484/0.312 | 0.312/0.062 | 0.094 | 0.484 | NO |
| orthogonal_detached_s1303 | 0.320 | 0.609/0.344 | 0.000/0.000 | 0.000 | 0.391 | NO |
| authored_joint_s1303 | 0.047 | 0.031/0.000 | 0.141/0.000 | 0.000 | 0.031 | NO |
| authored_detached_s1303 | 1.000 | 1.000/1.000 | 1.000/1.000 | 1.000 | 1.000 | YES |

## Auxiliary Retention

- `glorot`: retain_joint=`False` (authored_separate=`False`)
- `orthogonal`: retain_joint=`False` (authored_separate=`False`)
- `authored`: retain_joint=`False` (authored_separate=`True`)
