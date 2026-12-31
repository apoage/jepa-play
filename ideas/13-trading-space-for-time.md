# 13 · Trading space for time

30 December 2026 · A small mind with time to think · Research hypothesis

The owner's words behind this idea: "just small knot of inteligence ... plu maybe some live
weights around .. plus conectors" and "it can be realy fast .. realy realy fast so can do alot
of operatiosn before something goes out .. that gives huge buffer .. imagine reaosning in speeds
of 3000tps" (30 December 2026). "acctual parameter bottom would be somewhere around 250m and im
still open to go up to 2b ... but i wisht fill those 2bby something that i take from 2t model"
(30 December 2026). On 31 December 2026 the owner corrected a reading of this file: "thinking longer
is not realy main idea of that idea". *Claude's reading right after, which the owner answered with "hmm interesting":*
time is what makes the small size plausible. The main idea is a core that picks its own next move.

**If I give the same Knot another millisecond, what can it work out that it
couldn't work out before? Can it tell when that millisecond would be wasted?**

Imagine a model that can make thousands of small changes to its internal
state before speaking. I want it to spend ten on an easy question, take a
second look when two observations don't fit, and abandon a line of thought
when only new evidence can settle it. A fast clock gives it the opportunity.
Learning how to spend that time is the interesting part.

[Idea 12](12-a-knot-of-thinking-paths.md) asks what machinery we might take
from a giant. This idea asks how a much smaller brain could put that machinery
to work. One possibility is to reuse over time what the donor distributes
across space. Another is that the donor needs all those distinct transformations
and we lose something essential when we tie them together. We need a test that
can tell us which happened.

## How large is a thought?

A 2B-parameter Knot could have a small, frequently used core and a much larger
collection of intermittently used transformations. A 250M dense Knot might be
faster if choosing and moving the relevant pieces costs more than applying
everything. Both sizes are guesses. Start the experiment small enough to
compare many ways of spending the same budget.

Keep four accounts for each solved problem.

- **Stored machinery.** Count unique parameters and bytes, including routing,
  adapters and the library of operations. Report training-only copies separately.
- **Work performed.** Count active parameters per tick, unique parameters
  touched across the episode, repeated uses, arithmetic, estimated memory
  traffic and external reads. A shared block occupies space once and costs
  execution time every time it runs.
- **Temporary information.** Count state, live weights, retained observations,
  alternatives, caches and any workspace held by the environment.
- **Time paid.** Measure batch-one wall time to a correct decision on named
  hardware, including routing and synchronization. Report median and p95,
  timeouts and mistakes, plus throughput separately. Keep FP32 as reference.

At 3,000 internal updates a second, each update has about 333 microseconds.
Streaming 2B BF16 values from device memory on every update would demand
12 TB/s before any other traffic. This is arithmetic under a stated assumption,
not a speed forecast. Measure actual reuse and cache behavior. A tick, a token
and a useful reasoning step are three different units.

## Let different things change at different speeds

Start with stable recurrent weights and ordinary working state. Then ask what
would become possible with a few **live weights** around the core.

Suppose I learn halfway through a problem that two names refer to the same
place. I could keep that association in working state, write it to memory,
or temporarily change how later observations are transformed. Which one lets
me use it repeatedly without confusing it with yesterday's problem?

Compare a temporary update to an operator with an equal-byte state buffer
and a simple keyed store. Reset all three between independent episodes. Swap
the association halfway through and look for stale answers. Give the same
test to the next episode with the mapping reversed. Charge the update rule,
write cost and any retained information. A hidden scratchpad can swallow
the entire apparent advantage of a tiny core.

Longer-lived adaptations might eventually earn consolidation into stable
weights. Keep that a separate experiment. First ask whether a frequently
travelled path can be shortened while retaining its behavior on new content.
Interrupt it halfway with a correction. A shortcut that cannot reconsider has
lost a capability. Keep the original route available for comparison.

## First experiment · Freeze the world while Knot thinks

[Round 194](../notes/results/foreign-reply.md) showed that feeding a transformed
reply back as a new query enabled longer chains. The environment also supplied
records at each step. An extra step there can buy extra evidence. Here we want
to isolate the value of more computation on **the same evidence**.

Give a model a shuffled set of directed links, a start and a marked destination.
Ask whether the start reaches the destination. Include a broken chain and a
cycle. Pair instances differing in one decisive edge. Randomize node identities,
row order and irrelevant links. Balance labels and pad to the same size across
depths so length and padding cannot give away the answer. Present the entire
table once. Freeze its encoded representation. The model may revisit that
representation internally, with access costs counted. The simulator supplies
no next node, fresh observation, intermediate answer, hop count or winning path.

Start with a shared recurrent block near 16K active weights and a stop head.
Train on paths of one to four links. Reserve unseen identities and five to
eight links for extrapolation. Use the same frozen checkpoint at caps of
2, 4, 8 and 16 internal updates. Record a diagnostic prediction at every tick
in a separate forced run. In autonomous runs the model's first stop is final.
A cap without a stop counts as a timeout. Never select the best tick by label.

Compare three questions separately.

1. **Does more time help?** On the same examples count wrong-to-right and
   right-to-wrong changes, unresolved errors and cases where only confidence
   rises. Include a repeated unchanged-state control.
2. **Does Knot spend time well?** Compare learned stopping with a fixed budget
   and with randomly reassigned stopping times at the same mean work. Include
   the cost of deciding when to stop. A correct answer at tick four followed
   by a wrong answer at tick eight is a real regression.
3. **Can time replace size?** Compare against a wider, shallower model and an
   untied stack. Give each the same inputs and training examples. Report
   matched training compute and inference cost separately. Compare the best
   development-selected fixed schedules under a shared latency ceiling.
   Include a graph traversal script as a transparent task solution.

Proposed pilot gate, to lock before any held-out scoring. Use three training
seeds and 256 independently generated pairs per depth per seed. Count a pair
only if both answers are right. For each fit require at least ten percentage
points of paired improvement on long paths at cap 16 over cap 4, with at most
one point lost on short paths. Report paired uncertainty by world. For the
separate stopping claim require at least 20% less mean work than fixed 16
within one point of its accuracy on both depth ranges. For the size claim
require a smaller stored model to beat its larger comparator at matched
measured latency. Predeclare hardware, tolerance and the comparison grid in
the experiment brief. A ceiling at four ticks makes the depth test inconclusive.

A win here would establish a particular kind of computational reuse. Repeat
on a different task before generalizing. If extra time buys only confidence,
stop increasing the loop count. If useful intermediate states appear but the
model exits badly, work on stopping. If depth helps only with fresh evidence,
credit retrieval. If a smaller core wins only by waiting longer, report the
actual trade and let the application decide whether it is worthwhile.

## Reading leads

[Recurrent depth](https://arxiv.org/abs/2502.05171v2) and
[controlled compositional generalization](https://arxiv.org/abs/2604.07822v2)
motivate a depth sweep. [Do Loops Count as Reasoning Steps?](https://arxiv.org/abs/2612.25599v1)
motivates counting corrections separately from increased confidence.
[PonderNet](https://arxiv.org/abs/2107.05407v2) motivates a learned stopping
comparison. [Fast weights](https://arxiv.org/abs/1610.06258v3) motivate the
temporary memory control. None establishes that an extracted teacher trajectory
will work inside Knot.

## Expansion · What can we buy with one more pass?

30 December 2026 · After Claude's review of 41 experimental comparisons

Keep the original pilot and its proposed gates above as one branch of the
investigation. The review uncovered a reason to run a different first test.
A brain that solves every problem in four ticks cannot improve by ten points
at tick sixteen. It could fail our depth gate precisely because it discovered
a faster procedure. We need to distinguish three achievements.

| Question | Hold fixed | What would count |
| --- | --- | --- |
| Can time replace stored machinery? | Number of passes, reads, state and work per pass | A shared block keeps up with a sequence of different blocks using less storage. |
| Can the same brain benefit from more time? | Weights, task and available evidence | Extra passes correct more decisions than they spoil, or improve later choices. |
| Can the brain allocate its own time? | Mean work or latency budget | It spends the extra passes where they help more than a tuned schedule would. |

A fourth question cuts across all three. Can we recover the useful operation
from a larger donor, or must we train it again? A pass on one question earns
no automatic credit on the others.

### What the literature changes

The following are reported results from the review, with the source locations
needed to check them. We have not independently trained these models. Several
are recent preprints. The reviewer used extracted text, including for figures.

- **Where the information lives matters.** [Kohli et al., Fig. 7 and §6.3](https://arxiv.org/abs/2604.07822v2)
  study compositions of facts learned in weights. [Zhu et al., Fig. 3b](https://arxiv.org/abs/2612.25599v1)
  report one model improving from 32% to 82% on three-hop lookups in a supplied
  table as loops rose from one to three. They did not see the same pattern on
  fact chains or mathematics. A repeated lookup is a useful capability in its
  own right. Test whether the result survives when the facts move.
- **Finding the next operand may dominate.** [Chen, Fig. 2 and Table 3](https://arxiv.org/abs/2603.21676v3)
  reports a smaller recurrent model beating a larger fixed-depth one on graph
  reachability. An adjacency mask already supplied the neighbors. In
  [Guilhot et al., Fig. 5](https://arxiv.org/abs/2612.12889v1), supplying
  operand positions raised one frozen model from 21% to 95%. Measure the cost
  of finding the data separately from the cost of transforming it.
- **Practice changes the use of depth.** [Bansal et al., pp. 6–7](https://arxiv.org/abs/2202.05826v3)
  motivate input recall and varied training depths. [Yang et al., Fig. 2](https://arxiv.org/abs/2610.14456v1)
  describe spurious connections at greater depth. A depth sweep should detect
  useful refinement, a plateau and destructive drift.
- **The comparator can reverse the conclusion.** [LoopFormer, Table 1](https://arxiv.org/abs/2602.11451v1)
  reports worse perplexity than untied layers at equal block passes, despite
  substantial weight savings. [You et al., §3.2 and Table 2](https://arxiv.org/abs/2609.35748v1)
  motivate comparing against both fixed and adaptive allocation and measuring
  actual latency. The review found no demonstration settling the batch-one
  question for a core our size. That remains an open measurement.

Keep separate ledgers for repeated computation on fixed evidence, recurrence
over a stream of new inputs, and extra generated tokens or sampled attempts.
An explicit scratchpad can change both memory capacity and the computation
itself. Count its bytes, reads and writes. Compare all three where feasible.

### Branch A · Keep reachability and challenge the generator

The review's CPU sketch redirected one link into a distractor. A rule using
only incoming edge counts solved about 87% of long pairs. We reproduced that
number on the sketch. It describes one possible generator, not a measured
failure of a trained Knot. A degree-preserving exchange of destinations
removed that particular shortcut. It can require changing two edges, so keep
this variant distinct from the original one-edge pilot.

Before training, test edge counts, local neighborhoods, row positions, node
frequency, endpoint distance cues and a bag of edges. Keep each pair together
across splits. Define difficulty on the reachable member and score both labels
separately. Check with an exact solver. If a shortcut succeeds, keep its result
and revise the generator before declaring a fresh evaluation set.

Run one-hop traversal, search from both ends and parallel propagation as
references. The sketch's graph-squaring solver finished the long cases in
four updates. Its updates touch many nodes. Charge that work. Preserve the
16-versus-4 comparison for the original question about gains from extra time.
Also report the earliest reliable solution and the lowest-cost successful
algorithm. A ceiling at four ticks leaves the gain question unanswered.

### Branch B · Can one block do the work of eight?

**Recommended first new comparison.** Follow a chain of links. Each link
reorders three objects. For example, swapping the first two objects and then
the last two takes ABC to BCA. Reversing those operations gives CAB. A model
has to find the next instruction and carry forward what has already changed.

Use two equal-length chains, one selected by the start marker. Shuffle rows
and use fresh node identities. Read one table entry per tick through the same
interface in each arm. The model supplies the query. Record whether the
implementation actually scores all rows to make that read. Do not supply
the matching row or an intermediate product. Predict the final permutation
at tick eight. State exactly how a completed chain can preserve its answer.

For each matched pair keep topology, start, row order and length identical.
Change a relevant permutation by composing it with a nonidentity three-cycle.
The final answer changes while permutation parity stays fixed. Add separate
pairs that swap two noncommuting operations, preserving even the multiset of
instructions, and pairs that edit only the distractor, preserving the answer.
Score each member alone before combining the pair. Do not expose its partner.

| Arm | Stored transformation weights | Eight ticks | What it tests |
| --- | ---: | --- | --- |
| A · Shared | About 16K | Same block every tick | Uniform reuse |
| B · Independent | About 128K | Eight distinct 16K blocks | Equal work per tick with distinct weights |
| C · Thin | About 16K total | Eight smaller blocks | Equal block storage with less arithmetic |
| D · Shared plus adjustments | Shared block plus small learned changes | A common transform with a tick-specific adjustment | How much specialization buys back lost accuracy |

Start with A, B and C. D is an additional hypothesis inspired by the review.
Use a smaller internal bottleneck for C while retaining the same external state
width. Count shared input and output layers in total parameters. Give A and B
identical access to time information and equal initial-state information.
For D, compare fixed per-tick adjustments against adjustments selected from
state. Count both the selector and the adjustments. A tick index can quietly
supply an entire schedule.

Proposed training plan: five matched seeds per primary arm, lengths one to
four, fixed eight ticks. During training delay the start by zero to four ticks
so later untied blocks practise real transitions. Log the number of active
hops and terminal holds per block. Check a balanced schedule if exposure
differs materially. At evaluation release the start immediately for the
primary comparison. Reserve delayed starts that fit the cap for a separate
timing test. Use 512 fresh pairs per length, reporting one to four and five
to eight separately. Keep training examples matched and report training
compute separately because C is cheaper. Leave stopping, fast weights,
routing and donor initialization out of this first comparison.

**The shortcut audit is part of the task.** Under independent uniform guesses
the six-way answer gives 1/36 pair accuracy. That is a reference for one
guesser, not a universal chance floor. In the review's toy simulation, using
the right operations in random order still solved about 15% of long pairs.
The parity-only rule scored about 33% on singles and zero on pairs. Report
last-link, prefix-only, parity, unordered-product and shuffled-order controls.
Require a margin over the strongest relevant shortcut, fixed on development
data before testing. Compare state reset with recorded reads held fixed and
with live reads. The former isolates accumulation, the latter measures the
whole loop. A recorded read sequence supplies information.

Proposed decision rule for the primary comparison, pending a registered
brief. Use paired differences across training seeds. Require the lower
95% interval bound for A minus B to exceed −5 percentage points on both
ranges, and for A minus C to exceed +10 points on long chains. Require
absolute task competence and the shortcut margin as well. Choose those
floors, the interval method, multiplicity handling and seed budget before
opening held-out results. Show every seed. Five seeds may be inconclusive
even with thousands of test pairs. Do not pool episodes as training replicas.

- If A keeps up with B and beats C, test learned stopping on the same weights
  where possible. Claim storage savings on a uniform task only.
- If B wins clearly, try D and measure the minimum extra information per tick.
- If C matches A, a small untied model may suffice. Test a harder mixture of
  operations before paying for more recurrent work.
- If all fail at short lengths, supply correct operand positions in a diagnostic
  arm and test a wider block. Attribute any rescue to the supplied information.
- If estimates are too noisy, report the uncertainty. A tie requires evidence.

### Branch C · When is another thought worth having?

Train shallow comparators in their own right. Cutting a model trained for
many iterations down to one can exaggerate the value of depth. Cross fixed
and randomized training depths with evaluation caps. Compare access to the
original input on each pass against a state-only continuation.

Compare a learned stop decision with the best development-selected fixed
cap, a shuffled allocation of the same step counts, and a simple stability
rule. Preserve the original fixed-16 reference. On easy cases maintain an
early correct answer. On hard cases distinguish improvement, confidence
without correction and a late reversal. On impossible cases give credit
for spending a step to request evidence when a request is actually available.

A stable answer can hide useful preparation for the next question. Restore
an earlier hidden state while keeping the immediate answer fixed, then ask a
follow-up that depends on the intermediate work. [Zhu et al., p. 4](https://arxiv.org/abs/2612.25599v1)
already study state interventions. Our extension asks whether an apparently
redundant pass improves a later autonomous choice. Keep labels out of the
stop rule. An oracle that selects the best tick is a diagnostic ceiling only.

### Branch D · Live weights and corrections

[Fast weights, Table 1 and Appendix A.1](https://arxiv.org/abs/1610.06258v3)
matched hidden width, which can hide the cost of a square temporary matrix.
[Schlag et al., Figs. 2–3](https://arxiv.org/abs/2102.11174v3) motivate
testing overwrite explicitly. Compare adding a new association, decaying old
ones and correcting the difference between the requested and current value.
Give a keyed store and ordinary hidden state the same temporary byte budget.
Where two implementations compute the same attention rule, say so.

Measure how many bindings survive, how quickly an obsolete one disappears,
which unrelated bindings are damaged, and whether yesterday's association
leaks into a new episode. Sweep below and above the observed capacity.
Only then ask whether retaining a useful change across episodes pays for the
new risk of interference.

### Branch E · Can a shortcut still change its mind?

Keep the long procedure as a reference. Try shortcuts for two, four and eight
steps. [LoopFormer](https://arxiv.org/abs/2602.11451v1) motivates comparing
several execution lengths. The review also flags Shankar, ACL Student Research
Workshop 2026, Table 1, p. 1358, as a lead on distilling recursive jumps.
The review found no test of a correction arriving inside a skipped interval.

Deliver a changed goal at the same logical event in each version. Specify how
a shortcut receives that event. If it cannot observe the event, record the
missed opportunity separately from failing to use a visible correction.
Compare interrupting the shortcut, falling back to the original route and
recomputing from a saved state. Charge fallback work and cancellation latency.
A shortcut earns its place only if it preserves earlier skills and saves real
time on a mixture of ordinary and interrupted cases.

### Branch F · The machine gets a vote

At batch one compare dense, block-sparse and selectively activated execution.
Measure resident and cold cases separately. Include dispatch, synchronization,
cache misses and transfers. Record hardware, precision, compilation, warm-up,
clock regime, competing load and output parity. Time the entire decision as
well as the inner block. Hold the problem stream fixed. Report p50, p95,
energy if available, and correct decisions per second at a fixed error ceiling.

[Sparsity Roofline, Table 1](https://arxiv.org/abs/2310.00496v2) motivates
checking memory layout. [Deja Vu](https://arxiv.org/abs/2310.17157v1) studies
large models and [Fiddler](https://arxiv.org/abs/2402.07033v3) studies expert
placement. None predicts the crossover on a tiny Knot. Sweep 16K, 64K, 256K
and 1M only as the smaller tests justify it. Keep 16M, 250M and 2B as scale
hypotheses. Report where adding width costs less wall time than another tick.

### Branch G · Return to the donor

The strongest objection to Branch B is that we deliberately built a world
where the same operation is useful at every step. A donor may use successive
layers to do different jobs. Add chains mixing binding, revision and comparison
with unfamiliar combinations and intervention points. Give the model the
choice of operation and the option to stop. Fixed routing remains a control.

For a donor that first demonstrates the task, compare a sequence of distinct
transformations, a repeated shared approximation and the shared approximation
with small conditional adjustments. Match boundary inputs on development
examples. Test unseen content and altered intermediate evidence without
replaying the donor. Include one final update with the same aggregate effect
and the right updates in the wrong order. [Round 191](../notes/results/ordered-pulse.md)
shows why order needs its own control. [Round 195](../notes/results/compose-screen.md)
shows why the donor must qualify first.

The strongest result would be a smaller Knot that carries a useful procedure
into a new situation, chooses how long to use it, accepts an interruption and
finishes with its teacher disconnected. The separate branches tell us which
part worked if we fall short.
