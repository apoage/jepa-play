# Knot research tree

Start here, then read [AGENTS.md](AGENTS.md). [Open the offline browser view](research-tree.html) or [inspect the evidence](notes/results/rounds-196-217.md).

**Current goalposts** · A4b, D3 and F1. A goalpost moves only when its node closes after outside review. Agents may suggest branches. Only the owner adds them. Record one task per line with one node and one job. A reviewer cannot review their own build.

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
| D3 | Can a donor solve a multi-step task over several generated tokens? | open | — | [Round 200](notes/results/rounds-196-217.md#round-200) | The two-token screen failed. Supplying the intermediate token changes the task. |
| D4 | Can a small student reuse a donor procedure with the donor disconnected? | locked | D3 | [Idea 12](ideas/12-a-knot-of-thinking-paths.md) | A geometric correspondence alone gives no evidence of student improvement. |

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

## What counts as a change

- **A4b** uses J1711 as the written control. J1714 is an untrained proposal. Compare one controller trained on scripted decisions with a matched arm that learns from predicted consequences. Keep evidence, cost and compute comparable. Measure unnecessary requests, unsupported answers, reply retention and refusal separately. No new fit has been run.
- **D3** requires a donor to generate and use an intermediate result. Separate free generation from supplying the correct intermediate token. Verify changed inputs and complete groups before interpreting an internal path.
- **F1** must distinguish lack of progress from legitimate waits, including an approval, a resource lease and an active test. A timestamp alone cannot establish that an agent is stuck.

[Current thesis](ideas/10-research-path.md) · [Past audits](notes/research-history.md) · [Existing flagship](README.md#try-the-flagship)

Regenerate the browser view after edits with `python3 tools/research_tree.py`.
