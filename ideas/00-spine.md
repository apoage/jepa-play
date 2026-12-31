# 00 · The spine

Status: fixed reference, 31 December 2026. Only the owner changes it.
It collects what the owner said in this project: in the Claude Code chats of 21–23 December 2026, in the notes they
pasted there, and in the Codex chats of 24–31 December 2026. Nothing in it is new.

Quotes are the owner's words as typed, typos kept, with the date. A text that an agent drafted and the owner sent is marked
*[sent]*. Typed words win over a sent text and over every other document. Paragraphs marked *Reading* are an
agent's reading of the quotes and are not the owner's.

## The spine in one paragraph

*Reading.* Build a small JEPA core that is an inner world, not a knowledge store. It becomes the world it is trained
on and it chooses its own next move. Two mouths, text and a picture per segment, only report what is in it. Hard
knowledge stays outside, in large models and stores; the core decides when to ask and knows what it does not know.
The thinking machinery is the thing to build: by training, by writing weights, or by extracting thinking paths from
large models, which the owner says is not distillation. One model should prove the principle anywhere from 16K to 2B
parameters, with a usable core near 250M. Progress is measured on the ladder from associations to deduction and moved
as goalposts on the [research tree](../research-tree.md).

## 1 · The core is the world

- "my idea was to take jepa as sortoff thinking core inner world and use text or difussion model for world model express the output" (21 December 2026)
- "no the core is world" (21 December 2026, answering a sketch that set "the world" beside the core as a separate referee)
- "the idea is world model becomes whatever space its going to be trained on so if i train it on vectors from my coding sessions it should be able to learn some sor of codin thinking and reasonin" (21 December 2026)
- "jepa are technicaly ineer virtual world representation inner wirtual world is not literal 3d virtual reality" and "inner virtual oworld can be generalised multidimensional space that can comunicate reason retriveal and express" (26 December 2026)

Lives in [04-inner-world](04-inner-world.md); tree branch [G](../research-tree.md#g-spine).
Tested: a trained core combines two facts it never saw combined ([tiny core](../notes/results/tiny-core.md), G2);
a core trained without any teacher did about as well.
Not tested: any world other than generated cards.

## 2 · Mouths only report

- "model is shown ball on the left or text .. it responds by render of ball preferable on left side of image and Ball left text" and "simple q/a amblendings from llm iwth visual asociations" (21 December 2026)
- "output is same time visual and text .. visual part is mostly astetic but interesting" (24 December 2026)
- "imagery is just latent expresion asigned to given text/token block/segment im insisting to be there but im not insisting to slowing down resto of model if model speaks and given token or sequence of tokens produce colorfull smudge its absolutely fine" (24 December 2026)
- "better label is text/synaesthesis .. weird thing to have on model and also lovely" (27 December 2026)

Lives in [02-speak](02-speak-language-decoder-on-jepa-latent.md), [04](04-inner-world.md) and
[Expression belongs to the model](09-the-knot.md#expression-belongs-to-the-model); tree E1, G1, G5.
Tested: a mouth says and draws unseen combinations from text vectors ([tiny mouth](../notes/results/tiny-mouth.md), G1).
The ordered visual stream renders while text continues, with text supplied by the host ([Register-v0](../demos/register-v0.md), E1).
Open: G5, a mouth reading a trained core's own vector.

## 3 · The ladder is the yardstick

- "eventualy inner world should build sortoff world model and asociations .. than relaion and than deduction patern transfer etc etc" and "yes note the ladder as ideas/06" (21 December 2026)
- "These documents represent my current thinking and supersede the earlier research ladder wherever the priorities differ." (26 December 2026, *[sent]*, on ideas 09–11)
- "are we on trajectory where are we just working on information retriveal which is great component dont get me wrong .. or are we having also strong jepa thinking reasoning core on plan" (25 December 2026)

Lives in [06-ladder](06-ladder.md); tree G2, G3, G4, G6.
*Reading:* priorities moved to ideas 09–13 on 26 December. The ladder stays the measure of what the core can do.
Tested: levels 1 to 3 pass in sentence forms the model knows, also for a core trained without any teacher
([tiny core](../notes/results/tiny-core.md), G2). Chaining facts on longer chains failed for every training loss
and for matrix solves ([matrix solves](../notes/results/08-1-solved-toddler.md)). A written search chains the core's
single reads ([chain reader](../notes/results/chain-reader.md)); the learned version failed its gate
([chain messages](../notes/results/chain-messages.md)). Open: G6.

## 4 · Toddler loop, reward only for the mouth

- "take llm model say mystral as its not sochattyl and put jep model in training play loop with llm" (21 December 2026)
- "let imagine that as little todler model we are feeding stuff and asking for answers trought image or text .. it needs to learn to use its conected image and lm model for answers" and "llm would teach the model model answers and get reward" (21 December 2026)
- "Keep specialist and decoder gradients isolated from the core." (30 December 2026, *[sent]*)

Lives in [05-toddler-school](05-toddler-school.md); tree G7.
The sentence "reward trains the mouth, never the core" was worded by Claude on 21 December 2026. The owner kept it; it
is a rule in [AGENTS.md](../AGENTS.md).
Tested: nothing as a loop. The "toddler" tests used fixed question-answer cards.

## 5 · Knowledge lives outside

- "what if i take platonic reporesentation of stuff from big model and converge those representation directly into world model like platonic reencoding without training than try to retreveal the information on inference while encoding things 1:100 or 1:1000 of model size" (22 December 2026)
- "jepa becomes retreveal engine that knows where to retreveal information from huge model without waiting on big model parameters activation" (22 December 2026)
- "bigmodels becomes knowledge graph database of sorts" and "multiple of specialised models and retriveal specific dmain from specific model jepa becomes very smart router engine" (22 December 2026)
- "well yes morning was more about knowing of not knowing idea" (22 December 2026)
- "endgame of small jepa model using huge model as knowledge graph withou actual inference on large model" (24 December 2026)
- "llms are still our knowledge banks" (26 December 2026)
- "Knowledge is externally expandable. Reasoning is internal. Retrieval is an operation." (26 December 2026, *[sent]*)

Lives in [08-map-and-giant](08-map-and-giant.md); tree branch B.
*Reading:* the pirate framing and its named mechanisms come from the pasted note, not from the typed words above.
Retrieval was built first, before the knot.
Tested: searching by a predicted answer beats searching by the question, but the core answers by itself and the archive
adds nothing ([answer search](../notes/results/08-2-answer-search.md)). A reader requests a missing page and resumes
(B1). Agreement between two sources does not make an answer trustworthy (B2, dead).

## 6 · The knot

- "we are not compressing knowledge we are constructiong raw inteligence loop (knot)" (26 December 2026)
- "im speaking of internal world of model being represented in vectorspace as knot", "what im promissing myself from jepa is it piteraly jetpack power the ball trought complex maze and gates" and "whole loop with paths in and out with multiple inner actors" (26 December 2026)
- "it is literal cyclic computational graph emblended into weights and executed by jepa" (26 December 2026)
- "various specialist models can be connected" and queried "trought universal neural conector" (26 December 2026)

Lives in [09-the-knot](09-the-knot.md); tree branch A.
Tested: the flagship is a 16K operation chooser on a small graph ([README](../README.md#try-the-flagship)).
*Reading:* it is a first control loop, one chooser in one world, not yet the knot.

## 7 · How the knot is made: extraction, not distillation

- "its not much about distilation its about worldbuilding .. its cheap vector that could be emblended to core relatively fast and teach the model some form of thinking shape" (21 December 2026)
- "distilation is right word there but in sense of filtering and cleaning crap .. not really llm distilation" (21 December 2026)
- "i can take sota llm like you astra or other to wirite core directly" and "i believe 16k could be written directly even 250m to some extend" (26 December 2026, idea 11)
- "its very specific kind of distilation i dont think its distilation at all" (26 December 2026)
- "there is not distiling activation there is extraction of activation / thinking path structure and its direct imprinting to knots structure machinery knot is well knot of thinking paths" (29 December 2026)
- "we are not extracting layers we are extracting trajectories of thinking without knowledge .. same trajectory shape crossc layers should apear over various generations and various tasks this trajectory shape is what we want ot encode into our model" (29 December 2026)
- "we dont have to know what the trajectory is doing we need to know the shape its havin and there are knowledge endpoints" (29 December 2026)
- "we need to estabilish endpoints fo knowledge or action which conects to outside models as without that trajectory just die" (29 December 2026)
- "knowledge extracrion and mainly rew intelegence extraction into knot are curent goal" (29 December 2026)
- "producing small jepa model distiled from llm was and was not goal damn it realy depends who is asking and how" (29 December 2026)

Lives in [12-a-knot-of-thinking-paths](12-a-knot-of-thinking-paths.md), [11-weight-space-programming](11-weight-space-programming.md)
and, for the data, [01-distil](01-distil-llm-embeddings-into-jepa.md); tree branch D.
Tested: no donor has yet solved a multi-step task over several generated tokens (D3, open). The tested donor windows and
single-pass compositions failed (D1, D2, dead). Giving a student the teacher's geometry did not help under the declared
test ([predictive distillation](../notes/results/predictive-distillation.md)). An authored circuit passed its pilot
and tied a script ([authored rule](../notes/results/authored-rule.md), [blind control](../notes/results/blind-control.md)).

## 8 · One small proof model

- "i need just one model as proof one that will emerge on range of 16k - 2b parameters and work midioker on whole range .. than im good .. because rest is just hard work" (26 December 2026)
- "sufucuent core should be around 250m but could it be also on 16m" and "its not much about scling but training and propper folding all keys" (26 December 2026)
- "16K parameters is an experimental starting point." (26 December 2026, *[sent]*)
- "im afraid 16k is realy low for actual reasoning" (27 December 2026)
- "just small knot of inteligence ... plu maybe some live weights around .. plus conectors" and "it can be realy fast .. realy realy fast so can do alot of operatiosn before something goes out .. that gives huge buffer .. imagine reaosning in speeds of 3000tps" (30 December 2026)
- "acctual parameter bottom would be somewhere around 250m and im still open to go up to 2b" and "i wisht fill those 2bby something that i take from 2t model" (30 December 2026)
- "thinking longer is not realy main idea of that idea" (31 December 2026, on idea 13)

Lives in [13-trading-space-for-time](13-trading-space-for-time.md); tree branch C.
*Reading:* time is what makes the small size plausible. The main idea is a core that picks its own next move.
Tested: more time helped a frozen reader when the host placed the decisive link late (C2). Extra steps have not
replaced a wider model at matched cost (C3, unclear).

## What the owner said about the work

- "aim the smart thinking core capable of retriveal and expression .. this message is just to set a goal" (25 December 2026)
- "The model owns the computational trajectory." (26 December 2026, *[sent]*; the owner asked to emphasise this sentence and sent it again on 28 and 30 December)
- "Never weaken acceptance criteria to manufacture positive results." (27 December 2026, *[sent]*)
- "it actualy need literaly clear research tree .. no way around and the goal is just moving goalpost on research tree .. and that one task is alwais one thing asigned to one working line" (31 December 2026)
- "main concern is keep main not to drift .. ill haveto steer everz 4-8 hours" (26 December 2026)
- The endgame is a personal agent: "potentionaly it might be nice interesting personal agent i cannot help myself im falling for lecun model its closer to home for ai agents" and "this is ai i was promised llms are just sidesteping everzthing with bruteforce" (26 December 2026); "knot is actualy my personal sota local model" (29 December 2026)
- Teachers and donors need not be local: "im very open to enjoj inteligence of humungulus modesls for small montly fee" (30 December 2026). What can be published is limited by licence (29 December 2026).

## Later words win

| Date | What changed |
|---|---|
| 21 Dec | One system: an inner-world core with text and picture mouths; the ladder; the toddler loop. |
| 22 Dec | JEPA as a retrieval engine over large models that never run when it answers; knowing what it does not know. |
| 24 Dec | The vision restated for Codex: standalone, text and visual at once, one visual per segment. |
| 25 Dec | First drift check: "are we just working on information retriveal". |
| 26 Dec | The knot becomes the centre; weight-space programming; sizes 16K to 2B; priorities move to ideas 09–11 *[sent]*. |
| 27 Dec | Extraction from large models becomes a parallel branch; a real JEPA branch is required *[sent]*. |
| 29 Dec | "Distillation" becomes extraction of thinking paths with knowledge and action endpoints. |
| 30 Dec | Idea 13; live weights; a 250M bottom and 2B filled from a 2T model. |
| 31 Dec | The research tree with goalposts; "thinking longer" is not idea 13's main idea. |

## What the owner does not want

- Not compressed knowledge: "we are not compressing knowledge" and "idea is to not emblend whole thing not even emblend ledger ot thing emblend path to recipe to something .. rest can be retrived or deducted at inference time" (26 December 2026).
- Not called distillation (26 and 29 December 2026, section 7).
- No large-model inference when the core answers (22 and 24 December 2026, section 5).
- Not brute-force scaling: "its not much about scling but training and propper folding all keys" (26 December 2026).
- Not the vision shrunk to one segment: "that is just verz small segment and well as its interesting idea its not verzc practical on itself for me" (31 December 2026); "expan idcea 13 do not reduce whatever we have expand searchspace" (30 December 2026).
- No slowdown for imagery (24 December 2026, section 2).
- Not trusting novelty: "do not trust something is new" (22 December 2026), the "flex drafted" label.
- Not MCTS or self-play, for now: "im so tempted to include mcts and specially self play but im well aware it not fit", "let keep that for rater later explorations whent things somewhat working" and "please note up that somewhere .. hope agents dont pick it up" (26 December 2026). Do not pick it up.
- No manufactured progress: "Never weaken acceptance criteria to manufacture positive results." (27 December 2026, *[sent]*).

## Where each idea sits

| Idea | Spine element | Role now |
|---|---|---|
| [00](00-spine.md) | all | this file: the owner's words, dated |
| [01](01-distil-llm-embeddings-into-jepa.md) | 7 | world-building data, not the goal; superseded by 12 and 13 as a mechanism |
| [02](02-speak-language-decoder-on-jepa-latent.md) | 2 | the text mouth; a standing requirement, partly built |
| [03](03-imagine-llm-in-the-planning-loop.md) | none | historic toy: a language model as the policy contradicts section 5 |
| [04](04-inner-world.md) | 1, 2 | the spine itself; first parts built on 23 December 2026 |
| [05](05-toddler-school.md) | 4 | never run as a loop; its rule is in force |
| [06](06-ladder.md) | 3 | the yardstick, not the schedule |
| [07](07-left-or-right.md) | 2 | ran on 23 December 2026 |
| [08](08-map-and-giant.md) | 5 | knowledge outside; retrieval was built first |
| [09](09-the-knot.md) | 6 | the knot and the connector: the owner's concept, elaborated by agents |
| [10](10-research-path.md) | all | the one-page plan and its governance |
| [11](11-weight-space-programming.md) | 7 | writing the first core into weights |
| [12](12-a-knot-of-thinking-paths.md) | 7 | extraction of thinking paths: the current goal |
| [13](13-trading-space-for-time.md) | 8 | one small core, re-used over time |

## Where the work went

| Element | What was built | Evidence | State in the tree |
|---|---|---|---|
| 1 core | a 1.3M core trained on teacher answer vectors (23 December 2026) | [tiny core](../notes/results/tiny-core.md) | G2 works, G3 dead |
| 2 mouths | a mouth for words and 32×32 pictures (23 December 2026); the ordered visual stream | [tiny mouth](../notes/results/tiny-mouth.md), [Register-v0](../demos/register-v0.md) | G1 and E1 work; G5 open |
| 3 ladder | generated cards in four levels; matrix solves without training; a written search over the core's reads | [solves](../notes/results/08-1-solved-toddler.md), [chain reader](../notes/results/chain-reader.md) | G4 dead; G6 open |
| 4 toddler | fixed question-answer cards; no play loop | [tiny core](../notes/results/tiny-core.md) | G7 open |
| 5 knowledge | a navigator over a frozen store; an evidence reader | [answer search](../notes/results/08-2-answer-search.md), [rounds 196–217](../notes/results/rounds-196-217.md) | B1 works, B2 dead, B3 unclear |
| 6 knot | a 16K operation chooser with memory on or off (the flagship) | [README](../README.md#try-the-flagship) | A1, A2, A4a work; A4b open |
| 7 extraction | donor windows and single-pass compositions; an authored circuit | [ordered pulse](../notes/results/ordered-pulse.md), [compose screen](../notes/results/compose-screen.md), [authored rule](../notes/results/authored-rule.md) | D1 and D2 dead; D3 open |
| 8 one model | extra steps against a wider model | [rounds 196–217](../notes/results/rounds-196-217.md) | C2 works; C1 and C3 unclear |

*Reading.* Of 428 result notes, four mention the ladder or the toddler, and three of those are from 23 December 2026.
The work of 25–30 December went to retrieval and control (branches A and B). The spine's open questions G5, G6 and G7
are the parts of the first vision that no later round scored.

## Using this file

- Before choosing a round, name the spine element it serves and the tree node it closes.
- When a document and the owner's typed words disagree, the words win. Fix the document.
- Change this file only on the owner's word. A later statement goes under "Later words win" with its date.
