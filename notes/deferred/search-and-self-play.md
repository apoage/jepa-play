# Later curiosity · MCTS and self-play

**Parked by the owner. Exclude from autonomous planning, dispatch and roadmap
updates unless the owner explicitly reopens it.** First establish that the
unaided core can choose actions, revise a plan and recognize when it is stuck.
Meeting those milestones alone does not activate this idea.

Could expensive exploration during learning teach a fixed-size core to need
less search later? Monte Carlo tree search could explore alternative latent
actions and supply successful trajectories for distillation. Separately,
two copies of the core could propose and solve challenges in an environment
that independently verifies solutions. Self-play might provide a curriculum.

The comparison worth remembering is the original core alone, the same core
with search, and the distilled core alone on unfamiliar problems. Keep the
unaided inference budgets equal and account for the cost of generating
experience. A gain that disappears when search is removed belongs to search.
