# Pirate JEPA: the map and the giant

*"Who needs a model when you have a mind?"*

Status: **flex drafted**, 2026-12-22. Retrieval started on 2026-12-25, earlier than planned, and is now tree branch B. The pirate framing is
the draft's own; the owner's words behind it are in [the spine](00-spine.md).
Merged from the owner's P-JEPA notes (same day) and the chat about the map and the giant.

## In one line

A tiny JEPA navigator that knows what it does not know, steers through knowledge kept on cheap storage, and hands its ideas to a small
language model to say out loud.

## Core ideas

1. **Ignorance map.** Known and unknown are both explicit, with a pointer to where the missing thing might be.
2. **Hallucination fee.** Inventing things is expensive.
3. **The pirate.** A small, fast generalist living in a big model's representation space. If the Platonic hypothesis holds, it should not care
   much which model that is.
4. **Hard knowledge lives outside.** The pirate learns that it exists, where it is and how to look for it, as a kind of tool call.
5. **Knowledge is search, thinking is a small loop.** Sparse reads from storage replace most of the RAM.
6. **Vector flow, not brute force.** Predict where to go next, and go there.

**The map compresses, the facts do not.** The shape of a small world may fit in 1:100 or 1:1000 of the size. The facts will not.

## Parts

| Part | Size | Job |
|---|---|---|
| Pirate (JEPA) | millions of parameters | keep the state, predict the next useful point, track ignorance, choose where to look |
| Ledger | tiny | where it looked, when, and how well |
| Archive | disk, may be slow | knowledge harvested from a big model: linked vectors, text, source, date |
| Specialists (later) | any | asleep until the archive has a hole they can fill |
| Speaker (LLM) | single-digit billions, about 2 GB at 4-bit for 3-4B | turn the idea it is given into words |

In the toddler of 06 the speaker is the small mouth that also draws. The big speaker is for when the world outgrows balls.

## The loop

1. Predict the vector of what is needed next.
2. Jump to the nearest stored point and read a few KB.
3. Update the state and the ledger.
4. Repeat, turn back if drifting, or stop.
5. Pass the result to the speaker, holes included.

Ordinary RAG usually searches for text that resembles the *question*. This searches for what the *answer* should look like: "ping" goes looking
for pong. (HyDE is a relative, but it has an LLM write a fake answer first.)

## The ignorance map

"Nothing found" hides several situations:

| State | Pirate word | Action |
|---|---|---|
| Known, with source | Mine | use it |
| Never looked | Dunno | go see |
| Looked, not there | Empty | do not repeat for a while |
| Had it, lost it | Gone | refetch from the source |
| Known but old | Mine, stale | check first |
| Two versions disagree | Conflict | show both, do not blend |

(The original notes used "Gone" for both *looked, not there* and *had it, lost it*. The actions differ, so they need two words. "Empty" is a
suggestion.)

- **Go see** is the action: pick a door and look.
- **Tombstones:** when a memory is dropped, keep its topic, source and date. The content goes, the hole keeps its shape.
- **Not purely binary:** a poor look is not a full look. Store its quality and let it fade with time.
- **Absence expires.** Otherwise one lazy search becomes a permanent false "does not exist".

## The hallucination fee

| Outcome | Score |
|---|---|
| Correct | +1 |
| "I don't know" | 0 |
| Wrong | -c |
| Go and look | small cost |

- Answer only when confidence is above `c / (1 + c)`. With c = 3 that is 75 %.
- Charge it against truth, not entropy: a model can be confidently wrong.
- The threshold is only as good as the confidence. Set and check it on cards kept only for that.
- Start low and raise it, or the toddler only learns to say "dunno".
- Charge the speaker too: a claim that did not come from the pirate costs.
- **Where it may reach (open):** the README says reward trains the mouth, never the core. That still fits if the fee trains the speaker and a small
  "answer, look or dunno" head, while the map learns from prediction only.

## Why harvest instead of streaming the giant

A big model has no shelves. A fact is spread over its weights and appears only when the model runs.

Rough numbers, a trillion parameters at 4-bit (about 500 GB) on a 150 MB/s disk:

- one full pass: almost an hour
- with 3 % active: about 15 GB, or 100 seconds per token

Harvest once and navigate the result:

- 50 reads at about 10 ms: half a second
- a billion 1 KB entries: about 1 TB

Two things those numbers leave out:

- **Finding the nearest point costs too.** A billion vectors x 64 bytes is 64 GB, more than the 53 GB of RAM here, and an index on disk needs
  several reads per hop.
- **1 TB does not fit.** This machine has about 170 GB free. A million entries is about 1 GB plus 64 MB of vectors: start there.

**The trade:** the pirate rides the giant's memories, not its mind. What was not harvested is not there.

## Pirate to speaker

- **Text** for names, numbers and dates: precise and readable.
- **Vectors** for the shape of the thought: a small trained adapter turns the state into virtual tokens.
- **Holes travel too:** tag each piece with its state, and train the speaker to say the hole out loud.

## The baseline: the toddler who never went to school

Copy the teacher's map by solving, not by training. No gradient descent.

1. **Teacher:** embed about 20 phrasings of each card and average them. Wording should mostly cancel, meaning should stay.
2. **Shrink:** PCA to about 64 numbers.
3. **Encoder for new inputs:** ridge regression from cheap features to those numbers.
4. **Predictor:** ridge regression from question vector to answer vector.

If a trained pirate cannot beat a few matrix solves, it learned nothing interesting. Guess: association is easy, relations are partly linear,
deduction breaks. Where it breaks is what training is *for*.

## Later: the council

Several specialists, each with its own domain and vector language, and one small translator each into the shared space. A router asks "who handles
this?" and forgets. This one predicts what the specialist will say, calls only if unsure, and lets the surprise update the state now and the map
later.

## Tests, in order

| # | Test | Passes if | Idea is wrong if |
|---|---|---|---|
| 1 | **Solved toddler** on the cards of 06, per level | beats the average-vector score of 07 on association | it cannot even do that |
| 2 | **Search by predicted answer** vs. by question vector | predicted answer finds the right card more often | question search does as well: then it is plain RAG, use that |
| 3 | **Multi-hop:** two- and three-hop questions vs. plain vector search | the pirate wins | it drifts and plain search wins |
| 4 | **Missing fact:** remove one fact | the speaker says it is missing | the speaker fills the hole itself |
| 5 | **Moved object:** hide it, move it unseen, ask | "it was there, but that was a while ago", then it checks | it answers from the stale memory |
| 6 | **Right door:** several sources, one has the answer | beats random choice, and costs less than always searching | always searching is as cheap |
| 7 | **Council:** one toy specialist knows colours, one positions: "where is the red thing?" | calls both, combines them, stays quiet when it already knows | "always call both" is as good and as cheap |
| 8 | **Ship swap:** change the underlying model, train only a new adapter | keeps most of its score | it needs retraining: the Platonic bet failed |
| 9 | **Size:** small model plus pirate vs. a model 10 times larger, counting RAM and seconds | close in score, much cheaper | the big model simply wins |

**I'll believe it if** (owner's draft): the pirate beats plain vector search on two- and three-hop questions, and says "dunno" when the answer has
been removed. That is tests 3 and 4 together.

**Cheap first version:** harvest a mid-sized open model on one narrow topic the owner knows well. Test 1 needs even less.

## Risks and traps

- **Collapse:** everything maps to one point and is predicted perfectly. Frozen target embeddings mostly avoid this.
- **Hop drift:** at 95 % per hop, ten hops land about 60 % of the time; at 80 %, about 11 %. That assumes no recovery, so turning back is worth a lot.
- **Not knowing what to ask:** a small thinker still needs enough concepts to search well.
- **Lying translator:** the speaker fills gaps from its own half-memories.
- **Platonic bet fails:** the pirate may not move between models with only a new adapter.
- **Calls fall for the wrong reason:** fewer lookups is only good while accuracy holds.
- **Phrasings leak:** hold out whole cards and whole phrasings; fit PCA and ridge on the training part only.
- **A big archive can fake intelligence:** report cards whose answer is stored separately from cards whose answer is not.
- Harvested models and specialists are local open models, as in the repo rules.

## Is it conscious?

No claim. The wiring resembles one theory, Global Workspace: many specialists, one small shared stage. The right wiring does not show that anyone is
home. What can be measured is humbler: does it keep a state, does it know what it does not know, does it notice when it was wrong?

## Prior art

arXiv titles and abstracts checked on 2026-12-22. **No full paper has been read.**

| Work | Overlap |
|---|---|
| [Agentic-JEPA](https://zenodo.org/records/20237490/files/agentic-jepa-v2-preprint.pdf?download=1) | from the owner's search, not rechecked: JEPA world model on an LLM agent's backbone (closest match) |
| EpicWorldModel (`2610.05996`) | JEPA whose uncertainty guides exploration |
| Why Language Models Hallucinate (`2509.04664`) | grading rewards guessing over admitting uncertainty: the argument behind the fee |
| MASH (`2510.01152`) | pay-per-search training, search as a sign of not knowing |
| One Adapter Pair per Model (`2608.09521`) | shared space across language models, one linear adapter pair each: closest to the ship swap |
| LLM Agents Already Know When to Call Tools (`2605.09252`) | need for a tool can be read from hidden states with a linear probe |
| Proving and Improving the PRH with JEPAs (`2610.39302`) | separate JEPAs agree up to one rotation, given good views |
| **Rebuttal:** Same-State Pairs Make One JEPA Proof of the PRH Vacuous (`2611.16182`) | says the uniqueness claim is empty in the ideal case |

**What the rebuttal means here.** If training only ever pairs a scene with *itself*, nothing says how different scenes relate, so many different maps are
equally good. The experiments in the first paper are a separate matter. For us: cards must also link *different but related* things, and the ship swap
is a real test, not a formality. The solved toddler borrows its map from a teacher, so it does not depend on that proof.

**Possibly new:** a tiny navigator that works across LLMs, plus a ledger of where and how well it looked, plus choosing tools by how much ignorance they
should remove. No "Pirate JEPA" turned up in the owner's quick search.

**Not searched yet:** harvesting a model into a navigable vector archive, and the pirate-to-speaker handover.

## Open questions

- Which memory edge case comes first? (The original notes call this "experiment layer 8, a fix for memory edge cases".)
- What gets harvested: hidden states, text, or both?
- How does the pirate notice that it has drifted?
- How small can the speaker get before it stops following the shape?
- May the fee train anything inside the pirate?

---

*"Here be dragons" is a valid output.*
