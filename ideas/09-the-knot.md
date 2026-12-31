# The knot and the universal neural connector

The owner's concept of 26 December 2026, written up and elaborated by agents. The owner's own words for it are in
[the spine](00-spine.md); where they differ, the quotes win. A companion to [Inner world](04-inner-world.md)
and [The map and the giant](08-map-and-giant.md). This describes the system we want to discover.
It makes no claim that the current experiments have built it.

**The knot is the learned structure of possible cognitive motion. Thinking is the actual motion through that structure.**

The owner's own formulation: "it is literal cyclic computational graph emblended into weights and executed by jepa"
(26 December 2026).

## What we want the weights to hold

Imagine a ball falling through a forest of pegs. In a feedforward model it passes through
successive layers. In a looped model we can send it through a stretch of the forest again.
Now give the ball a jetpack. Where should it steer? Which gate is worth opening? When
should it turn back, send another actor down a different path, or leave the maze to get
something it needs?

The jetpack stands for the ability to **choose what computation to do next**. Repeating
a block gives the model time. Learning how to spend that time is the research problem.

The inner world can represent a physical scene, an argument, a program, a goal, or
several incompatible explanations for the same observation. Picture a knot as a
low-dimensional shadow of the paths through that much higher-dimensional space.
The analogy leaves the mathematical geometry open.

- **Weights** shape which transformations are available and how to choose among them.
- **Working state** holds the situation, unfinished questions, candidate futures and evidence.
- **A trajectory** is the particular sequence of internal and external actions taken this time.

Several actors might share the same weights and carry different working states. One could
explore a possibility while another tests what would disprove it. We want to see how much
of that organization can emerge. A fixed committee with named jobs would answer a different
question *(the agents' wording)*. JEPA supplies a way to learn predictive representations. Steering, coordination
and stopping remain open problems.

## Learn the path to the recipe

Suppose a table of answers can be replaced by a recipe. Go one step further. Can the
core learn how to find, reconstruct, test or adapt the recipe when the need arises?
Sometimes it can deduce everything locally. Sometimes it needs one fact. Sometimes it
needs a skill that would be expensive to carry permanently.

The working bet is that we can make **the same size core** more capable over successive
rounds of training. Look for memorized tables, contradictory shortcuts and wasted capacity.
Change the examples so those shortcuts fail. Check that the improved procedure transfers
and that earlier skills survive. A useful core at 16 million or 250 million parameters
would be interesting. Both sizes are guesses. The first proof can be much smaller.

The owner's range: "i need just one model as proof one that will emerge on range of 16k - 2b parameters
and work midioker on whole range" (26 December 2026). "acctual parameter bottom would be somewhere
around 250m and im still open to go up to 2b" (30 December 2026).

## Borrow a blueprint from a large model

An existing LLM may serve two independent purposes.

1. **Teacher.** Look for reusable transformations in how its internal states change
   when evidence is added, a relation is reversed or a hypothesis is ruled out.
   Try teaching the smaller predictor those changes. Compare against learning from
   answers alone and from scratch at matched training cost. The hope is to inherit
   useful structure and save training. Whether it survives the change of architecture is unknown.
2. **Knowledge bank.** Extract searchable information offline. Reading a frozen token
   embedding gives one kind of evidence. Obtaining contextual activation trajectories
   requires running the teacher during preparation. Neither requires running it when
   the finished agent answers.

The small core should still reason with both sources disconnected and identify what
it cannot establish.

**Update, 29 December 2026.** The owner redefined what is taken from a large model: "there is not
distiling activation there is extraction of activation / thinking path structure and its direct
imprinting to knots structure machinery". A trajectory needs "endpoints fo knowledge or action
which conects to outside models as without that trajectory just die". That thesis is
[Idea 12](12-a-knot-of-thinking-paths.md). Role 1 above is its first form; role 2 remains the
retrieval endgame.

## A universal neural connector with a trainable interface

*The owner's sentence: specialists can be connected and queried "trought universal neural
conector" (26 December 2026). The adapter diagram and the 3D bracket example below are the
agents' elaboration of it.*

**A skill should be queryable.** A fact store can return an observation. A specialist
can perform a transformation that the core has never learned to perform itself.
The core needs a way to ask for that transformation, interpret the result and decide
what to do with it.

Keep the interaction familiar to the core while allowing the translation to vary
with the specialist. One possible first design uses a learned adapter in each direction.

```text
core state + intent  →  request adapter  →  specialist's native inputs
        ↑                                            ↓
  revise or act      ←  reply adapter    ←  result or failure
```

Different specialists may use different vector widths, numbers of tokens, modalities
or action spaces. The shared part is the ability to express an intent and constraints,
receive evidence about the outcome and continue thinking. How much of that interface
can itself be learned is part of the experiment.

**Example — designing a 3D bracket.** The core knows where two mounting holes must
stay and that a part must clear a moving arm. It asks a geometry specialist for a
candidate shape. A collision check reveals that the arm clips one corner halfway
through its travel. The core asks for a local revision, retains the hole constraints
and checks the revised motion. A missing specialist should leave the core able to
explain the design and say which clearance it could not verify.

For a first test, freeze both the core and the specialist and train only the interface.
Replace the specialist with a second implementation and fit a new adapter. Keep the
core unchanged. Test unseen constraints, incorrect replies and disconnection. Compare
with a simple structured tool call. Count adapter parameters and training cost so we
can tell if the supposed connector has quietly learned the entire task.

Specialists return proposals or evidence. A reply can change working state without
rewriting core weights. Keep decoder and specialist training gradients out of the core.

## Expression belongs to the model

A colorful smudge is a visual utterance in its own right. It has the same standing
as the words. A researcher plotting a latent trajectory is doing something separate.
Each spoken or written segment carries its own latent visual expression, linked by
segment identity and order. Render asynchronously so thinking and speech never wait.
The same link can synchronize visuals with later TTS playback.

## What would convince us we have a first knot?

Give one small core unfamiliar problems where the right next move varies. Some need
another internal step, some need a fact, some need a specialist and some cannot be
answered. Change the available resources without changing the core. Let it choose.

Compare its choices with answering immediately, repeating a fixed number of steps,
always retrieving and following a scripted route under the same compute budget.
Check whether changing an intermediate result changes the subsequent plan in the
right way. Record wrong confident answers, unnecessary calls and missed opportunities
alongside success. Verify that every response, including an abstention, has its visual.

The first useful result would be modest. The core discovers a way through a problem,
changes course when evidence warrants it, and carries that procedure into another
world whose facts and tools have changed.
