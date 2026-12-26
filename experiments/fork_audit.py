"""J317-fork-audit: Separate fork decision acquisition, transfer, and upstream control.

Compares frozen J314 recurrent policies (``jepa_play.read_action``) on TRAIN
(313000..313031) and FRESH (317000..317031) paired quartets for ``d1, d2 in (1, 2)``,
``goal in (0, 1)``, ``order in (0, 1)``, and ``mode in ("flip", "keep")`` under:
1. Closed-loop autonomous execution via ``revision_eval._run_episode``.
2. Teacher-prefix replay up to and including fork landmark ``e0`` (scoring the
   unmasked 7-way argmax immediately after consuming ``e0``).

CLI (exclusive output directory):
    python -m experiments.fork_audit --data-dir .data/j314/first --output .data/j317/first
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import revision_eval as j315
from experiments import revision_world as j313
from experiments.branch_env import INSPECT_0, INSPECT_1
from experiments.memory_world import MemoryEnv
from jepa_play import read_action

EXPERIMENT_ID: str = "J317-fork-audit"
TRAIN_SEEDS: Tuple[int, ...] = tuple(range(313000, 313032))
FRESH_SEEDS: Tuple[int, ...] = tuple(range(317000, 317032))
DELAYS: Tuple[int, ...] = (1, 2)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
AUDIT_MODES: Tuple[str, ...] = ("flip", "keep")
QUARTET_SIZE: int = len(ORDERS) * len(AUDIT_MODES)  # 4
EXPECTED_QUARTETS_PER_SPLIT: int = (
    len(TRAIN_SEEDS) * len(DELAYS) * len(DELAYS) * len(GOALS)
)  # 256


def _expected_side(order: int, goal: int, mode: str) -> int:
    return int(order) ^ int(goal) ^ int(mode == "flip")


def _expected_fork_action(order: int, goal: int, mode: str) -> int:
    return INSPECT_1 if _expected_side(order, goal, mode) == 1 else INSPECT_0


def _first_disagreement(actions: Sequence[int], demo: Sequence[int]) -> str:
    fork_idx = len(demo) - 2
    max_len = min(len(actions), len(demo))
    for i in range(max_len):
        if int(actions[i]) != int(demo[i]):
            if i < fork_idx:
                return "before_fork"
            if i == fork_idx:
                return "at_fork"
            return "after_fork"
    if len(actions) != len(demo):
        i = max_len
        if i < fork_idx:
            return "before_fork"
        if i == fork_idx:
            return "at_fork"
        return "after_fork"
    return "none"


def _replay_teacher_prefix(
    world: Any,
    demo: Sequence[int],
) -> List[np.ndarray]:
    """Replay demo prefix excluding the last two actions (fork choice and answer).

    Returns the sequence of observations from reset up to and including ``e0``.
    Never exposes target or post-fork observations.
    """
    prefix = tuple(int(a) for a in demo[:-2])
    env = MemoryEnv(world)
    obs = env.reset()
    prefix_obs: List[np.ndarray] = [np.asarray(obs, dtype=np.float32)]

    done = False
    for step_idx, action in enumerate(prefix):
        if done:
            raise RuntimeError(f"Episode terminated early during prefix at step {step_idx}")
        obs, _outcome, done = env.step(action)
        prefix_obs.append(np.asarray(obs, dtype=np.float32))

    if done:
        raise RuntimeError("Episode terminated before fork landmark e0")
    if not j315._is_e0(obs):
        raise RuntimeError("Teacher prefix did not reach fork landmark e0")
    if env.invalid != 0:
        raise RuntimeError(f"Teacher prefix had {env.invalid} invalid actions")
    return prefix_obs


def _verify_paired_prefix_invariance(
    prefix_by_case: Mapping[Tuple[int, str], List[np.ndarray]],
) -> None:
    """Verify paired quartet prefixes share final e0 obs and differ only by previews/witness."""
    keys = [(order, mode) for order in ORDERS for mode in AUDIT_MODES]
    ref_obs = prefix_by_case[keys[0]]
    ref_len = len(ref_obs)
    ref = np.stack(ref_obs)
    replies = np.flatnonzero(ref[:, 65])
    if len(replies) != 1 or np.any(ref[:, 66:70]) or np.any(ref[:, 77]):
        raise RuntimeError("Unexpected reply, action or timing channel")
    for key in keys[1:]:
        cur_obs = prefix_by_case[key]
        if len(cur_obs) != ref_len:
            raise RuntimeError(f"Prefix length mismatch for {key}: {len(cur_obs)} != {ref_len}")
        cur = np.stack(cur_obs)
        changed = set(np.flatnonzero(np.any(cur[:, :32] != ref[:, :32], axis=1)))
        expected = {1, 2} if key[0] != keys[0][0] else set()
        if key[1] != keys[0][1]:
            expected.add(int(replies[0]))
        if changed != expected or not np.array_equal(cur[:, 32:], ref[:, 32:]):
            raise RuntimeError(f"Unexpected prefix differences for {key}")
        if not np.array_equal(cur_obs[-1], ref_obs[-1]):
            raise RuntimeError(f"Final fork observation differs across quartet for {key}")


def _decide(
    per_fit: Mapping[str, Mapping[str, Any]],
    total_quartets: int,
) -> str:
    """Apply integer-count decision rule from the J317 brief."""
    if total_quartets <= 0:
        raise ValueError("total_quartets must be positive")
    fit_keys = sorted(per_fit.keys())
    all_train_pass = all(
        per_fit[fk]["train_forced_quartets"] * 10 >= 9 * total_quartets
        for fk in fit_keys
    )
    if not all_train_pass:
        return "prioritize_acquisition"

    any_transfer_drop = any(
        (per_fit[fk]["train_forced_quartets"] - per_fit[fk]["fresh_forced_quartets"]) * 5
        >= total_quartets
        for fk in fit_keys
    )
    if any_transfer_drop:
        return "prioritize_transfer"

    all_fresh_pass = all(
        per_fit[fk]["fresh_forced_quartets"] * 10 >= 9 * total_quartets
        for fk in fit_keys
    )
    any_closed_drop = any(
        (per_fit[fk]["fresh_forced_quartets"] - per_fit[fk]["fresh_closed_quartets"]) * 5
        >= total_quartets
        for fk in fit_keys
    )
    if all_fresh_pass and any_closed_drop:
        return "prioritize_upstream_control"

    return "inconclusive"


def _check_shortcuts(
    seeds: Sequence[int],
    make_world_fn: Callable[..., Any],
) -> Dict[str, Any]:
    """Verify keep_initial and reply_only shortcuts fail quartets on expected target."""
    results: Dict[str, Any] = {}
    for variant in ("script", "keep_initial", "reply_only"):
        script = j315.RevisionScript(variant)
        forced_quartets = 0
        total_quartets = 0
        for seed in seeds:
            for d1 in DELAYS:
                for d2 in DELAYS:
                    for goal in GOALS:
                        total_quartets += 1
                        ok = True
                        for order in ORDERS:
                            for mode in AUDIT_MODES:
                                world = make_world_fn(seed, d1, d2, order, goal, mode)
                                demo = j313.demo_actions(d1, d2, order, goal, mode)
                                prefix_obs = _replay_teacher_prefix(world, demo)
                                script.reset()
                                choice = 0
                                for obs in prefix_obs:
                                    choice = int(script.act(obs))
                                if choice != _expected_fork_action(order, goal, mode):
                                    ok = False
                        if ok:
                            forced_quartets += 1
        results[variant] = {
            "forced_quartets": forced_quartets,
            "total_quartets": total_quartets,
        }
    return results


def run_audit(
    fits: Mapping[int, Mapping[str, Any]],
    output_dir: Path | str,
    *,
    train_seeds: Sequence[int] = TRAIN_SEEDS,
    fresh_seeds: Sequence[int] = FRESH_SEEDS,
    make_world_fn: Optional[Callable[..., Any]] = None,
    jitted_step_fn: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Run J317 fork audit and write ``summary.json`` and ``traces.jsonl``."""
    if not fits or not train_seeds or not fresh_seeds:
        raise ValueError("Audit requires fits, train_seeds, and fresh_seeds")
    if len(train_seeds) != len(fresh_seeds) or any(
        len(set(xs)) != len(xs) for xs in (train_seeds, fresh_seeds)
    ):
        raise ValueError("Splits require equal sizes and unique seeds")
    out_dir = Path(output_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory must be exclusive/empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    wm_fn = j313.make_world if make_world_fn is None else make_world_fn
    step_fn = j315._make_jitted_step() if jitted_step_fn is None else jitted_step_fn

    fit_seeds = sorted(int(k) for k in fits.keys())
    fp_before: Dict[str, str] = {
        str(fs): read_action.param_fingerprint(fits[fs]) for fs in fit_seeds
    }

    splits: Tuple[Tuple[str, Sequence[int]], ...] = (
        ("TRAIN", train_seeds),
        ("FRESH", fresh_seeds),
    )

    traces_path = out_dir / "traces.jsonl"
    per_fit: Dict[str, Dict[str, Any]] = {}
    invariance_checked = 0

    with traces_path.open("w", encoding="utf-8") as fh:
        for fs in fit_seeds:
            pname = f"fit_{fs}"
            params = fits[fs]
            fit_stats: Dict[str, Any] = {
                "fit_seed": fs,
                "train_forced_quartets": 0,
                "train_closed_quartets": 0,
                "fresh_forced_quartets": 0,
                "fresh_closed_quartets": 0,
                "total_quartets": len(train_seeds) * len(DELAYS) * len(DELAYS) * len(GOALS),
                "disagreements": {
                    "TRAIN": {"none": 0, "before_fork": 0, "at_fork": 0, "after_fork": 0},
                    "FRESH": {"none": 0, "before_fork": 0, "at_fork": 0, "after_fork": 0},
                },
            }

            for split_name, seeds in splits:
                forced_q_key = f"{split_name.lower()}_forced_quartets"
                closed_q_key = f"{split_name.lower()}_closed_quartets"

                for seed in seeds:
                    for d1 in DELAYS:
                        for d2 in DELAYS:
                            for goal in GOALS:
                                quartet_forced_ok = True
                                quartet_closed_ok = True
                                prefix_by_case: Dict[Tuple[int, str], List[np.ndarray]] = {}

                                for order in ORDERS:
                                    for mode in AUDIT_MODES:
                                        demo = j313.demo_actions(d1, d2, order, goal, mode)
                                        exp_fork = _expected_fork_action(order, goal, mode)

                                        # 1. Closed-loop autonomous rollout on fresh MemoryEnv.
                                        world_cl = wm_fn(seed, d1, d2, order, goal, mode)
                                        env_cl = MemoryEnv(world_cl)
                                        state_cl = jnp.asarray(params["h0"], dtype=jnp.float32)

                                        def _neural_act(obs: np.ndarray) -> int:
                                            nonlocal state_cl
                                            out = step_fn(
                                                params,
                                                jnp.asarray(obs, dtype=jnp.float32),
                                                state_cl,
                                            )
                                            state_cl = out.state
                                            return int(jnp.argmax(out.logits))

                                        rec = j315._run_episode(
                                            env_cl,
                                            policy_name=pname,
                                            seed=seed,
                                            d1=d1,
                                            d2=d2,
                                            order=order,
                                            goal=goal,
                                            mode=mode,
                                            choose_action=_neural_act,
                                        )

                                        # 2. Teacher-prefix replay to e0 on fresh MemoryEnv.
                                        world_tp = wm_fn(seed, d1, d2, order, goal, mode)
                                        prefix_obs = _replay_teacher_prefix(world_tp, demo)
                                        prefix_by_case[(order, mode)] = prefix_obs

                                        state_tp = jnp.asarray(params["h0"], dtype=jnp.float32)
                                        forced_choice = 0
                                        for obs in prefix_obs:
                                            out = step_fn(
                                                params,
                                                jnp.asarray(obs, dtype=jnp.float32),
                                                state_tp,
                                            )
                                            state_tp = out.state
                                            forced_choice = int(jnp.argmax(out.logits))

                                        forced_correct = bool(forced_choice == exp_fork)
                                        disagreement = _first_disagreement(rec["actions"], demo)
                                        fit_stats["disagreements"][split_name][disagreement] += 1

                                        if not forced_correct:
                                            quartet_forced_ok = False
                                        if not rec["success"]:
                                            quartet_closed_ok = False

                                        public = {k: v for k, v in rec.items() if k != "q_reads"}
                                        public["fit"] = fs
                                        public["split"] = split_name
                                        public["forced_choice"] = forced_choice
                                        public["forced_correct"] = forced_correct
                                        public["first_disagreement"] = disagreement
                                        fh.write(json.dumps(public) + "\n")

                                _verify_paired_prefix_invariance(prefix_by_case)
                                invariance_checked += 1
                                if quartet_forced_ok:
                                    fit_stats[forced_q_key] += 1
                                if quartet_closed_ok:
                                    fit_stats[closed_q_key] += 1

            per_fit[pname] = fit_stats

    fp_after: Dict[str, str] = {
        str(fs): read_action.param_fingerprint(fits[fs]) for fs in fit_seeds
    }
    fingerprints_unchanged = fp_before == fp_after
    total_quartets = len(train_seeds) * len(DELAYS) * len(DELAYS) * len(GOALS)
    if not fingerprints_unchanged:
        raise RuntimeError("Frozen weights changed")
    decision = _decide(per_fit, total_quartets)
    shortcuts = _check_shortcuts(fresh_seeds, wm_fn)

    for variant, counts in shortcuts.items():
        if counts["forced_quartets"] != (total_quartets if variant == "script" else 0):
            raise RuntimeError(f"Failed control {variant}")
    summary: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "train_seeds": [int(s) for s in train_seeds],
        "fresh_seeds": [int(s) for s in fresh_seeds],
        "delays": list(DELAYS),
        "orders": list(ORDERS),
        "goals": list(GOALS),
        "modes": list(AUDIT_MODES),
        "total_quartets_per_split": total_quartets,
        "decision": decision,
        "criteria": {
            "pass_pct": 90,
            "drop_pp": 20,
            "pass_min_quartets": (9 * total_quartets + 9) // 10,
            "drop_min_quartets": (total_quartets + 4) // 5,
        },
        "fingerprints": {
            "before": fp_before,
            "after": fp_after,
            "unchanged": fingerprints_unchanged,
        },
        "invariance_quartets_checked": invariance_checked,
        "shortcuts": shortcuts,
        "fits": per_fit,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("--data-dir", type=Path, default=Path(".data/j314/first"))
    parser.add_argument("--output", type=Path, default=Path(".data/j317/first"))
    args = parser.parse_args(argv)

    from experiments import revision_fit as j314

    fits = j314.load_frozen(args.data_dir)
    run_audit(fits, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
