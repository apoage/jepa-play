"""Combine tick-two goal revision with the seven memory evidence tests."""
import json
from pathlib import Path

import jax

from experiments import checkpoint_panel as panel
from experiments import feedback_batch, feedback_eval, goal_pulse, memory_world
from experiments.revision_score import CONDITIONS


def episodes(params, step, label, seeds, *, conditions=CONDITIONS):
    for seed in seeds:
        for mode in memory_world.MODES:
            for delay in goal_pulse.DELAYS:
                for order in goal_pulse.ORDERS:
                    for goal in goal_pulse.GOALS:
                        for schedule, relation in conditions:
                            initial = goal_pulse.initial_goal_for(relation, goal)
                            twin = memory_world.make_world(seed, delay, order, initial, mode)
                            encode = goal_pulse.make_episode_encoder(
                                schedule, twin.goal_vec.copy(), base_encode=feedback_batch.encode
                            )
                            row = feedback_eval.run_memory_episode(
                                label, goal_pulse.MEMORY_VARIANT, seed, delay, order,
                                goal, mode, params, step_fn=step, encode_fn=encode,
                            )
                            yield dict(row, schedule=schedule, relation=relation)


def main():
    args = panel._build_parser().parse_args()
    params, step, label = panel._load_model(args)
    digest = panel.numeric_tree_digest(params)
    directory = Path(args.out)
    directory.mkdir(parents=True, exist_ok=False)
    with jax.default_matmul_precision("highest"), (directory / "rows.jsonl").open("x") as f:
        for row in episodes(params, step, label, args.seeds):
            f.write(json.dumps(row) + "\n")
    if panel.numeric_tree_digest(params) != digest:
        raise RuntimeError("Frozen weights changed")
    (directory / "identity.json").write_text(json.dumps(dict(model=args.model, digest=digest)))


if __name__ == "__main__":
    main()
