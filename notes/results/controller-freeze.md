# J261 · Construction record and trajectory audit

The first five research deliverables after J254 cover the action test,
evaluator, shared interface, shortcut control and frozen builder. J258 was
an advisory scout. Reviews, repeats and documentation are excluded.

| Evidence | Decision |
|---|---|
| [J256](fresh-actions.md) | The written decision function and hard conjunction tied. Ordinary training failed on seed 299. Stop tuning this head. |
| [J257](../../experiments/branch_env.py) | The evaluator supplies a cursor, a bookmark, action semantics, the budget and the scoring rules. A policy must issue its own commands. |
| [J259](../../experiments/recurrent_policy.py) | One FP32 equation supports all initializations. The interface exposes state, logits, margins and a detached visual latent. It does not yet deliver a rendered response. |
| [J260](branch-clock.md) | A stateless clock rule solved every development pair with the raw observations. Hide the clock and prior action, merge the save and restore signals, and require mirrored cases. |
| [J261](../../experiments/written_controller.py) | Construction is frozen before behavioral evaluation. The circuit explicitly programs search phases. Even perfect execution would leave emergence open. |

## Construction provenance

One Gemini 4 Neon XHigh author invocation received the equations, tensor
shapes, observation layout, operation semantics, goal rule and budget.
The author reported no examples, simulator access, forward calls, evaluation
feedback or fitting. The lead and independent reviewer checked construction
without stepping the policy. The [freeze test](../../tests/test_written_controller.py)
pins the 290-line source and generated tensors. There are 287 nonzero
entries in 15,694 FP32 slots. Dense parameters occupy 62,776 bytes.
No checkpoint is required.

The goal comparison uses a threshold on L1 distance. Despite shorthand in
the original source, nearby distinct vectors can activate the match signal.
Saturated gates may also impede subsequent gradient training. Neither
precision tolerance nor learning speed follows from this construction.

## Next decision

Use the same frozen network for complete and incomplete problems. Inspect
each choice and charge every operation. Reset state after a return to
measure dependence on remembered history. A failure stays in the record.
Any redesign that uses pilot feedback requires fresh worlds and a separate
label. A pass would justify a comparison with learned control at the same
size. Retrieval, asynchronous expression and generalization to unfamiliar
layouts still need evidence from one model.
