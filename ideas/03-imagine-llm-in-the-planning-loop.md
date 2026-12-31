# Imagine: text-conditioned planning in latent space, with an LLM as the policy

Status (2026-12-31): a historic toy, not a plan. A language model as the policy contradicts the goal: "small jepa model using huge model as
knowledge graph withou actual inference on large model" (owner, 24 December 2026). See [the spine](00-spine.md).

**Question.** If the JEPA latent is linearly readable by a language model (from `01`) and the LM can describe it (from `02`),
can the LM *drive* it: propose an action in words, have the predictor roll the latent forward, and read the result back?

**Why it might work.** Language-conditioned world models already read descriptions of dynamics (`2511.22904`) and navigation
instructions (`2603.26741`). JEPA-WAM (`2609.20277`) connects generated visual instructions to world-action models through
JEPA latents. TC-JEPA (`2605.03245`) shows a text conditioner can shape latent prediction. The missing piece on the reading
list is an LLM *in the planning loop* over a JEPA, proposing candidate actions and scoring imagined outcomes in words.

**Loop (the toy).**
```
state s_t -> JEPA encoder -> z_t ----------------------> LM: "what happens if action a?" -> a
              action-conditioned predictor(z_t, a) -> z_{t+1} -> decoder -> words -> LM scores "closer to goal?"
repeat for K candidates (5-10), pick the best, execute or step the simulator
```
This is planning-by-latent-rollout with an LLM as the scorer, the thing V-JEPA 2 does with MPC (4 minutes a move on a 4090)
and INTACT does without search (16 ms). The LM makes it slower than INTACT and more general than both. That trade is the experiment.

**Smallest test.** PushT or TwoRoom from the LeWorldModel / INTACT task set in simulation. K=5 candidates, horizon 3. Metric:
success rate against (a) INTACT's search-free policy, (b) random candidate choice, (c) goal-image MPC. Report the time per move.

**What would falsify it.** The LM choosing no better than random among candidates, which would mean the latent->words decoder
(`02`) is losing the information the planner needs.

**Honest expectation.** This is the weakest of the three as a research result, because OpenVLA-OFT at 97.1% on LIBERO is the
real bar and a toy loop will not approach it. The point is to learn where the LM-in-the-loop breaks: at long horizons (the
"rollouts are kinematic, not dynamic" failure, `2607.05966`), or at stalls (`2611.25415`).

**Compute.** Latent rollouts are cheap; the LM calls are the cost. K=5 x horizon 3 = 15 short LM calls per move. Use a 0.5B-1.5B
model with KV cache reuse; well under a second per move on the 3090 is plausible but not measured.
