# 12 · A knot of thinking paths

Owner's architectural thesis · 29 December 2026 · Open hypothesis

Written by an agent in the first person, from the owner's messages of 29 and 30 December 2026.
The owner's own words are quoted in [the spine](00-spine.md); where they differ, the quotes win.

**What is the machinery that lets a mind find a path to a solution? Can we
take that machinery out of a large model and make it work in a small one,
with different knowledge and a life of its own?**

Imagine a model that knows a million recipes. What I want to carry away is
the ability to find a way to make dinner when half the ingredients are missing,
the cupboard has changed and nobody has written down a recipe for this case.

I call the structure of possible thinking paths the **Knot**. Thinking is
the movement through it. **The model owns the computational trajectory.**

## What I would look for inside a large model

Run the model on many different problems. Look at how its internal state
moves as it works. A path might stretch across layers, continue through
several generated tokens, or appear again in another task. Look for families
of paths that turn, split, converge or loop in similar ways. Ask whether
something recognizable survives a change of subject, vocabulary, answer,
model family or generation.

I don't expect to recognize all the useful machinery by name. If we start
by asking where the model compares two things, we already have a theory of
what to look for. Leave room to find a pattern that nobody thought to ask
about. Call it path 472. Collect examples of how it starts, what changes
along the way, what it touches and where computation goes next. We can
investigate whether it matters long before we can explain what it means.

The shape is a clue. Two curves may look alike because both inputs ended
at the same token position. Two very different curves may implement the
same operation in different coordinates. The interesting question is what
happens when we disturb a path, change the information passing through it
or try to use it somewhere else.

## Where a path touches the rest of the world

Think of the extraction as surgery on a synthetic brain. Cut out a piece of
wiring and it may go silent. Perhaps the piece was useless. Perhaps we cut
the connection that supplied the next thing it needed.

Imagine a path that pauses halfway through a problem. In its original model,
a fact became available there. Inside Knot that fact may never have been
stored. Can we recognize the point of need, let Knot form a request, supply
a compatible answer and let the computation continue? Can we change the
answer and see the rest of the path adapt?

This is a possible way to separate knowledge from intelligence **at the point
where they interact**, even if they are tangled together in the donor's weights.
We may never find a clean anatomical division between them.

Look for places where observations enter, knowledge is requested and returned,
an action changes the world, or a thought becomes available for expression.
Some apparent exits may lead back inside. A partial result could re-enter the
same path, start a different one, or send the model back to reconsider an
earlier choice. These are possibilities to discover. How many interfaces exist
and whether they are discrete remain open questions.

The owner's name for these places is endpoints: "we need to estabilish endpoints
fo knowledge or action which conects to outside models as without that trajectory
just die" (29 December 2026).

## What should survive the operation

A recording of the path tells us where one thought went. What I want to
encode in Knot's weights is **what made that motion possible**, so a new
thought can travel a related path and arrive somewhere else.

The large model may spend many layers on a computation. A small recurrent
model might spend time instead, reusing a transformation as often as the
problem requires. Translating between their spaces may change every numerical
weight. The test is whether the reconstructed machinery still works under new
conditions. Measure what works immediately after construction, what had to be
fitted with feedback, and what only appeared after training.

A collection of working pieces is still missing something essential. Who
decides which one to enter? What makes the model stay with a line of thought,
try a second one, investigate a gap, abandon a bad idea or decide it has
enough evidence? The connections and the ability to navigate them are part of
the intelligence we are looking for. Leave room for that organization to
emerge. Measure exactly how much of it we supplied.

## The small brain I want to build

Knot should be able to work alone. When the evidence is already present it
should use it. When something essential is missing it should be able to tell
us what it needs or decline to guess. Connecting a database, graph, frozen
model export or another specialist should expand its reach. A trainable
connector could let different sources serve the same internal request.

Language gives it a voice. A parallel visual stream gives each segment of
thought an expression, even if it is only a moving patch of colour. Neither
interface should have to solve the problem for it.

A recurrent JEPA is one promising way to learn anticipation and stabilize
the reconstructed dynamics. Direct weight construction, predictive training
and the imprinting of thinking-path structure can all contribute. The thesis
should survive a change of architecture, model size, donor or training method.

The owner does not call this distillation: "its very specific kind of distilation
i dont think its distilation at all" (26 December 2026). "there is not distiling
activation there is extraction of activation / thinking path structure and its
direct imprinting to knots structure machinery" (29 December 2026). On the goal
itself: "producing small jepa model distiled from llm was and was not goal damn it
realy depends who is asking and how" (29 December 2026).

## What would convince me, and what would change my mind?

Take one anonymous path. Recover its behavior with recorded inputs at its
boundaries. Now take those recordings away. Give the small model unfamiliar
information and a way to investigate. Change a fact that matters, then one
that doesn't. Vary how many passes the solution requires. Disconnect the
store. Watch whether the same frozen core makes appropriate decisions about
what to do next, including when to stop.

If it only works when we replay the donor's activations, we have reproduced
an episode. If the connector supplies the answer or the evaluator chooses
the sequence, they deserve the credit. If a simple authored rule or an
equally trained student does just as well, the value of extraction remains
unproven. If the paths repeatedly lose their function outside the donor,
we should reconsider whether they are separable at the scale we chose.

The first meaningful success could be very small. Find one piece of machinery
we didn't have to name in advance, reconstruct it, and show that Knot can
choose to reuse it to solve a problem its donor never demonstrated to it.

---

Read alongside [The map and the giant](08-map-and-giant.md),
[The knot and the universal neural connector](09-the-knot.md),
[Research path and governance](10-research-path.md) and
[Weight-space programming](11-weight-space-programming.md).
