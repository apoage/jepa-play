# Knot research tree

Start here, then read [AGENTS.md](AGENTS.md). [Open the offline browser view](research-tree.html) or [inspect the evidence](notes/results/rounds-196-217.md).

**Current goalposts** · A4b, D3, F1 and G5–G9. A goalpost moves only when its node closes after outside review. Agents may suggest branches. Only the owner adds them. Record one task per line with one node and one job. A reviewer cannot review their own build.

Branch G holds the spine: the owner's first vision, in [the owner's own words](ideas/00-spine.md). Read it first.

**Works** means the named behavior was observed within the stated limits. **Dead** retires the particular claim tested. **Unclear** leaves the comparison unresolved. **Open** marks a current goalpost. **Locked** requires its listed predecessors to work. A dash means no prerequisite. A node describes one testable claim. The results belong to different models.

## A Control

| ID | Question | State | Prerequisites | Evidence | Main limit |
|---|---|---|---|---|---|
| A1 | Can a reader save an alternative and return after a dead end? | works | — | [Round 202](notes/results/rounds-196-217.md#round-202) | The host supplied a fork flag, action labels, branch order and a bookmark. False YES answers remained. |
| A2 | Does successor prediction improve longer action sequences? | works | — | [Round 213](notes/results/rounds-196-217.md#round-213) | The host supplied successors, a goal rule, a step cap and action labels. Cues can guide the action directly. |
| A3 | Does a learned target space beat raw successor targets? | unclear | — | [Register-v0](notes/results/rounds-196-217.md#register-v0) | Raw targets tied on the register task. The graph comparison remains unresolved. |
| A4a | Can frozen predictions revise a choice after an edit? | works | — | [Register-v0](notes/results/rounds-196-217.md#register-v0) | The host supplied the edit, all candidate starts and the comparison. Tests reused exposed programs. |
| A4b | Can a controller learn when to ask? | open | A4a | [J1711](notes/results/rounds-196-217.md#j1711) | J1714 is untrained. Compare learning from predicted consequences with scripted labels. |
| A5 | Can one frozen policy revise a plan after a misleading report? | locked | A4b, B3 | [J1711](notes/results/rounds-196-217.md#j1711) | Covert substitutions defeated every answer that depended on the reply. |

## B Outside knowledge

| ID | Question | State | Prerequisites | Evidence | Main limit |
|---|---|---|---|---|---|
| B1 | Can a reader request a missing page and resume a chain? | works | — | [Round 196](notes/results/rounds-196-217.md#round-196) | The host supplied the addressable records, availability flag and query retention. False records caused errors. |
| B2 | Does agreement alone establish that an answer is trustworthy? | dead | — | [Round 197](notes/results/rounds-196-217.md#round-197) | Two sources can repeat the same wrong answer. |
| B3 | Can the reader detect an irrelevant reply before using it? | unclear | — | [Request-v0](notes/results/rounds-196-217.md#request-v0) | The learned gate regressed. The request-stamp checks remain unverified. |
| B4 | Can the same controller handle optional memory and contradictory evidence? | locked | A4b, B3 | [Round 216](notes/results/rounds-196-217.md#round-216) | Reliable responses must survive both connected and disconnected tests. |

## C Time instead of size

| ID | Question | State | Prerequisites | Evidence | Main limit |
|---|---|---|---|---|---|
| C1 | Can shared weights replace distinct layers under matched work? | unclear | — | [Idea 13](ideas/13-trading-space-for-time.md) | Input accounting alone cannot establish equivalence. Reset and schedule controls still matter. |
| C2 | Does more time help a frozen reader on longer chains? | works | — | [Round 199](notes/results/rounds-196-217.md#round-199) | The host placed the decisive link late and supplied the graph, history and stop targets. |
| C3 | Can extra steps replace a wider model at a matched cost? | unclear | — | [Round 215](notes/results/rounds-196-217.md#round-215) | No preference passed across all starts. Every fit made a false YES decision. |
| C4 | Can a controller allocate extra time to difficult evidence requests? | locked | A4b | [Round 215](notes/results/rounds-196-217.md#round-215) | The existing cap comparison allowed extra steps without requiring them. |

## D Machinery from big models

| ID | Question | State | Prerequisites | Evidence | Main limit |
|---|---|---|---|---|---|
| D1 | Did three ordered interventions beat a single change at exit? | dead | — | [Round 191](notes/results/ordered-pulse.md) | The selected 8B window tied the one-step control. Other paths remain untested. |
| D2 | Could either tested donor compose two lookups in a single pass? | dead | — | [Round 195](notes/results/compose-screen.md) | Both failed the development gate under one fixed prompt. |
| D3 | Can a donor solve a multi-step task over several generated tokens? | open | — | [Round 219](notes/results/d3-protocol-v2.md) | Under reply rule v2.2 neither donor passes: the 4B missed held (free chains 45 of 48 with 9 of 12 complete groups against 10; sums 41 of 48 with 8 of 12) and the 8B missed development. Readers found that the rule forgives chain overshoots (14 of 45 on held) and fails sums whose totals are right after lookup lines (17 of 21 sampled). A reply rule v2.3 is owed. The host supplied prompts and assistant prefixes; supplied answers may be copied. Frozen donor continuations are not student training or evidence of causal use of an intermediate. |
| D4 | Can a small student reuse a donor procedure with the donor disconnected? | locked | D3 | [Idea 12](ideas/12-a-knot-of-thinking-paths.md) | A geometric correspondence alone gives no evidence of student improvement. |
| D5 | Does a thinking-path shape recur across tasks inside one donor? | locked | D3 | [Idea 12](ideas/12-a-knot-of-thinking-paths.md) | No qualifying donor yet. A shape has no computable definition yet. |
| D6 | Can knowledge and action endpoints be located in a donor's trajectory? | locked | D3 | [Idea 12](ideas/12-a-knot-of-thinking-paths.md) | Never searched for. |

## E Voice and visuals

| ID | Question | State | Prerequisites | Evidence | Main limit |
|---|---|---|---|---|---|
| E1 | Can text continue while its ordered visual stream renders? | works | — | [Register-v0](demos/register-v0.md) | The host supplies narration, segment IDs, the rendering queue and color mapping. |
| E2 | Can one frozen core express uncertainty after revising a plan? | locked | A5, E1 | [Register-v0](demos/register-v0.html) | The existing replay uses authored text and selected traces. |

## F Real use

| ID | Question | State | Prerequisites | Evidence | Main limit |
|---|---|---|---|---|---|
| F1 | Can a watcher notice when the owner’s agents are stuck? | open | — | [Director guide](tools/knot-director.md) | The supervisor has simulated checks. Quiet time can also mean waiting for approval. |
| F2 | Can the watcher explain a stall without exposing private context? | locked | F1 | [Director guide](tools/knot-director.md) | An alert alone does not establish a correct diagnosis. |

## G Spine

| ID | Question | State | Prerequisites | Evidence | Main limit |
|---|---|---|---|---|---|
| G1 | Can a small mouth say and draw one text vector on combinations it never saw? | works | — | [Tiny mouth](notes/results/tiny-mouth.md) | From the teacher's text vectors, where the side word is in the caption. The host supplied the vectors, the 24 answers and the stamp grid. |
| G2 | Can a trained tiny core combine two facts it never saw combined? | works | — | [J08](notes/results/tiny-core.md) | Sentence forms of training. One loss in three is clearly above a lazy reader on new triples. A core trained without any teacher did about as well. The host supplied the teacher's answer vectors and the card code. |
| G3 | Could that core chain facts or answer in new sentence forms? | dead | — | [J08](notes/results/tiny-core.md) | One 1.3M model, five seeds. Longer chains lost to a reader of the end facts; new forms fell to 60–86 %. Other models untested. |
| G4 | Can matrix solves without training get past association? | dead | — | [Idea 08 test 1](notes/results/08-1-solved-toddler.md) | Two ridge solves on shrunk teacher vectors pass level 1 and stop there. The host supplied the word features. |
| G5 | Can a mouth read the side from a trained core's own vector when the caption lacks the word? | open | G1 | [Tiny mouth](notes/results/tiny-mouth.md) | The side is in the teacher's picture vector. The mouth trained on picture vectors said it in 19 % of unseen cards. No core in the results was trained from picture vectors. |
| G6 | Can a trained core chain facts on unseen cards, above a reader of the end facts? | open | — | [Ladder](ideas/06-ladder.md) | J08 and the solves stopped at two facts. A written search chains the core's single reads; the learned version failed its gate. |
| G7 | Can a language-model playmate teach the core in a loop, with reward touching only the mouth? | open | — | [Idea 05](ideas/05-toddler-school.md) | Never run as a loop. J08 learned from fixed question-answer cards and the teacher's answer vectors. |
| G8 | Can a language-model mouth describe a core's latent, and follow a swapped latent? | open | — | [Round 220](notes/results/lmouth-protocol-2.md) | The gate is not passed: on held-out combinations the mouth names the object (1.00) but the side at 0.45; the swap cell gives 0.48 against 0.75 (twin 0.00). The nearest training latent gives side 0.38: the latent before thinking carries the side weakly. One seed, smoke size; under protocol 2 the conflict reading is not tested. |
| G9 | Does a 64M core recombine better than the 1.3M core on new forms, longer chains and transfer? | open | — | [Round 221](notes/results/g9-first-64m.md) | The first 64M core fails the gate under one fixed budget (40,000 steps at batch 128): cells lost, 22.0 points below the 3.4M core trained the same way on longer chains and at 37.6 % on its own level-1 training rows. Its fits had not converged (loss 1.5 to 1.7 against 0.0046 for four of the five small InfoNCE cores (the fifth sidecar reports no loss)), so this is evidence about the budget and the recipe, not about size. On the world corpus the same budget converges neither the 16M nor the 64M cores ([Round 222](notes/results/world-first-fits.md): the world gate fails on the missing pair). A recipe that converges each size comes first. |
| G10 | Does an 8-bit 64M core keep its FP32 answers on the same cells? | locked | G9 | [Idea 13](ideas/13-trading-space-for-time.md) | 16K controllers flipped actions under INT8. Not tested at 64M. |

## What counts as a change

- **A4b** uses J1711 as the written control. J1714 is an untrained proposal. Compare one controller trained on scripted decisions with a matched arm that learns from predicted consequences. Keep evidence, cost and compute comparable. Measure unnecessary requests, unsupported answers, reply retention and refusal separately. No new fit has been run.
- **D3** requires a donor to generate and use an intermediate result. Separate free generation from supplying the correct intermediate token. Verify changed inputs and complete groups before interpreting an internal path.
- **F1** must distinguish lack of progress from legitimate waits, including an approval, a resource lease and an active test. A timestamp alone cannot establish that an agent is stuck.
- **G5** is scored on a core's own vector, never on the teacher's text vector. **G6** is scored on chain cells against a reader of the end facts, in known and new sentence forms. **G7** needs generated questions in a loop and the same core trained on fixed cards as the control. What each test must state is in [the spine](ideas/00-spine.md).
- **G8** is scored on unseen combinations with a swapped latent and a twin trained on shuffled pairs; the mouth must follow the latent, not the prompt. **G9** compares the 64M core with the 1.3M core and a same-size core trained without any teacher on the same cells. **G10** counts answer flips between the 8-bit and FP32 exports. **D5** needs a shape that recurs across tasks and is absent in shuffled controls. **D6** needs endpoints checked by intervention.

[The spine](ideas/00-spine.md) · [Current thesis](ideas/10-research-path.md) · [Past audits](notes/research-history.md) · [Existing flagship](README.md#try-the-flagship)

Regenerate the browser view after edits with `python3 tools/research_tree.py`.
