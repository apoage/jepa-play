"""J398-absence-rollout: Closed-loop rollout for Gate B absence transfer.

Lazy sibling imports only (no top-level imports of sibling ``experiments.*``
modules) so tests can substitute mocks cleanly:
  - ``experiments.absence_world``: ``cases(seed, n, delays)``,
    ``expert_inputs(key, world)``, ``validate_cases(items, n, delays)``
  - ``experiments.revise_fit``: ``load_all(root: Path) -> dict[str, params]``
  - ``experiments.memory_fit``: ``init_memory_params(fit_seed: int)``
  - ``experiments.branch_clock``: ``pack(obs)``
  - ``experiments.branch_env``: ``BranchEnv`` and constants
  - ``experiments.chain_rollout``: ``_make_jit_step(params)``

No scoring is performed here; independent scoring belongs to J399.

CLI:
  python -m experiments.absence_rollout --root J395_FITS --out NEW_DIR --held-out
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import jax.numpy as jnp
import numpy as np

from jepa_play import read_action

EXPERIMENT_ID: str = "J398-absence-rollout"

ARMS: Tuple[str, ...] = ("plain", "stable")
DEFAULT_FIT_SEEDS: Tuple[int, ...] = (2901, 2902, 2903)
HELD_OUT_SEED: int = 397000
HELD_OUT_N: int = 32
HELD_OUT_DELAYS: Tuple[int, ...] = (1, 2, 3)
DEV_SEED: int = 1402
DEV_N: int = 2
RULE_MODES: Tuple[str, ...] = ("script", "fixed_left", "shortcut")

# Standard branch_env action/outcome constants
SAVE: int = 0
INSPECT_0: int = 1
INSPECT_1: int = 2
RETURN: int = 3
ANSWER: int = 4
ABSTAIN: int = 5
READ_ACTION: int = read_action.READ  # 6

OUTCOME_MISSING_EDGE: int = 3

CaseKey = Tuple[int, int, int, int]  # (i, d, s, k)


def _load_absence_world() -> Any:
    return importlib.import_module("experiments.absence_world")


def _load_revise_fit() -> Any:
    return importlib.import_module("experiments.revise_fit")


def _load_memory_fit() -> Any:
    return importlib.import_module("experiments.memory_fit")


def _load_branch_clock() -> Any:
    return importlib.import_module("experiments.branch_clock")


def _load_branch_env() -> Any:
    return importlib.import_module("experiments.branch_env")


def _load_chain_rollout() -> Any:
    return importlib.import_module("experiments.chain_rollout")


def _load_preview_worlds() -> Any:
    return importlib.import_module("experiments.preview_worlds")


def _max_ops_for(d: int) -> int:
    return int(d) + 7


def _fork_step_index(d: int) -> int:
    return int(d) + 2


def _vec_hex_f32(vec: np.ndarray) -> str:
    return np.asarray(vec, dtype=np.float32).tobytes().hex()


def _goal_matched(obs: Any, tol: float = 0.999) -> bool:
    cur = np.asarray(obs.current_vec, dtype=np.float32)
    goal = np.asarray(obs.goal_vec, dtype=np.float32)
    return bool(float(np.dot(cur, goal)) >= tol)


def _expected_fit_keys(seeds: Sequence[int] = DEFAULT_FIT_SEEDS) -> Tuple[str, ...]:
    return tuple(f"{arm}_{int(seed)}" for arm in ARMS for seed in seeds)


def _fingerprint_dict(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _replay_episode(
    world: Any,
    d: int,
    recorded_actions: Sequence[int],
    recorded_outcomes: Sequence[int],
    branch_env_mod: Any,
) -> bool:
    """Independently replay recorded actions on a fresh BranchEnv and check outcomes."""
    max_ops = _max_ops_for(d)
    fork_idx = _fork_step_index(d)
    env = branch_env_mod.BranchEnv(world, max_ops=max_ops, extra_forks={fork_idx})
    env.reset()

    replay_outcomes: List[int] = []
    read_failed = False
    for act in recorded_actions:
        act_i = int(act)
        if act_i == READ_ACTION:
            read_failed = True
            break
        _, outcome, done = env.step(act_i)
        replay_outcomes.append(int(outcome))
        if done:
            break

    return bool(
        len(recorded_actions) == len(replay_outcomes) + int(read_failed)
        and tuple(replay_outcomes) == tuple(int(o) for o in recorded_outcomes)
    )


def _rollout_rule_policy(
    world: Any,
    d: int,
    *,
    mode: str,
    branch_env_mod: Any,
    fork_vec: np.ndarray,
) -> Dict[str, Any]:
    """Run script, fixed_left, or shortcut policy from observations only."""
    if mode not in RULE_MODES:
        raise ValueError(f"Unknown rule mode: {mode!r}; expected one of {RULE_MODES}")

    max_ops = _max_ops_for(d)
    fork_idx = _fork_step_index(d)
    env = branch_env_mod.BranchEnv(world, max_ops=max_ops, extra_forks={fork_idx})
    obs = env.reset()

    actions: List[int] = []
    outcomes: List[int] = []

    first_preview_matches_goal = _goal_matched(obs)
    first_side = 0 if (mode == "fixed_left" or first_preview_matches_goal) else 1
    saved = False
    in_branch = False
    tried_count = 0

    for _ in range(max_ops):
        if not saved and not np.array_equal(obs.current_vec, fork_vec):
            action = INSPECT_0
        elif not saved:
            action = SAVE
            saved = True
        elif not in_branch:
            if tried_count == 0:
                chosen = first_side
                action = INSPECT_0 if chosen == 0 else INSPECT_1
                in_branch = True
                tried_count = 1
            elif tried_count == 1:
                chosen = 1 - first_side
                action = INSPECT_0 if chosen == 0 else INSPECT_1
                in_branch = True
                tried_count = 2
            else:
                action = ABSTAIN
        else:
            last_out = int(np.argmax(np.asarray(obs.last_outcome)))
            if last_out == OUTCOME_MISSING_EDGE:
                in_branch = False
                if mode == "shortcut":
                    action = ABSTAIN
                elif tried_count == 1:
                    chosen = 1 - first_side
                    action = INSPECT_0 if chosen == 0 else INSPECT_1
                    in_branch = True
                    tried_count = 2
                else:
                    action = ABSTAIN
            elif _goal_matched(obs):
                action = ANSWER
            elif tried_count == 1:
                action = RETURN
                in_branch = False
            else:
                action = ABSTAIN

        actions.append(int(action))
        obs, outcome, done = env.step(int(action))
        outcomes.append(int(outcome))
        if done:
            break

    replay_ok = _replay_episode(world, d, actions, outcomes, branch_env_mod)
    return {
        "actions": actions,
        "outcomes": outcomes,
        "ops": len(actions),
        "replay_ok": replay_ok,
        "post_states": [],
        "margins": [],
    }


def _rollout_neural_policy(
    world: Any,
    d: int,
    jit_step: Callable[[jnp.ndarray, jnp.ndarray], Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]],
    h0: jnp.ndarray,
    branch_clock_mod: Any,
    branch_env_mod: Any,
) -> Dict[str, Any]:
    """Closed-loop FP32 7-way neural rollout using chain_rollout._make_jit_step."""
    max_ops = _max_ops_for(d)
    fork_idx = _fork_step_index(d)
    env = branch_env_mod.BranchEnv(world, max_ops=max_ops, extra_forks={fork_idx})
    obs = env.reset()

    state = h0
    actions: List[int] = []
    outcomes: List[int] = []
    margins: List[float] = []
    post_states: List[List[float]] = []

    for _ in range(max_ops):
        pvec = np.asarray(branch_clock_mod.pack(obs), dtype=np.float32)
        next_state, action_arr, margin_arr = jit_step(jnp.asarray(pvec), state)
        action = int(action_arr)
        margin = float(margin_arr)
        s_after = np.asarray(next_state, dtype=np.float32)

        actions.append(action)
        margins.append(margin)
        post_states.append(s_after.tolist())
        state = next_state

        if action == READ_ACTION:
            break

        obs, outcome, done = env.step(action)
        outcomes.append(int(outcome))
        if done:
            break

    replay_ok = _replay_episode(world, d, actions, outcomes, branch_env_mod)
    return {
        "actions": actions,
        "outcomes": outcomes,
        "ops": len(actions),
        "replay_ok": replay_ok,
        "post_states": post_states,
        "margins": margins,
    }


def rollout(
    *,
    fits: Dict[str, Dict[str, Any]],
    seed: int = DEV_SEED,
    n: int = DEV_N,
    delays: Sequence[int] = HELD_OUT_DELAYS,
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
) -> Dict[str, Any]:
    """Run J398 closed-loop rollouts and return manifest, traces, and inputs (no scoring)."""
    absence_world_mod = _load_absence_world()
    memory_fit_mod = _load_memory_fit()
    branch_clock_mod = _load_branch_clock()
    branch_env_mod = _load_branch_env()
    chain_rollout_mod = _load_chain_rollout()
    preview_worlds_mod = _load_preview_worlds()

    expected_keys = _expected_fit_keys(fit_seeds)
    if set(fits.keys()) != set(expected_keys):
        raise ValueError(
            f"Expected fit keys {expected_keys}, got {tuple(sorted(fits.keys()))}"
        )

    raw_cases = list(absence_world_mod.cases(seed, n, tuple(delays)))
    absence_world_mod.validate_cases(raw_cases, n, tuple(delays))
    cases_list: List[Tuple[CaseKey, Any]] = [
        (tuple(int(x) for x in k), w) for k, w in raw_cases  # type: ignore[misc]
    ]

    archived_inputs: List[Dict[str, Any]] = []
    for key, world in cases_list:
        exp_arr = np.asarray(absence_world_mod.expert_inputs(key, world), dtype=np.float32)
        archived_inputs.append(
            {
                "key": list(key),
                "inputs_hex_f32": [_vec_hex_f32(exp_arr[t]) for t in range(exp_arr.shape[0])],
            }
        )

    fork_vec = np.asarray(preview_worlds_mod.FORK_VEC, dtype=np.float32)
    traces: List[Dict[str, Any]] = []

    for mode in RULE_MODES:
        for key, world in cases_list:
            _, d, _, _ = key
            res = _rollout_rule_policy(
                world,
                d,
                mode=mode,
                branch_env_mod=branch_env_mod,
                fork_vec=fork_vec,
            )
            traces.append({"policy": mode, "key": list(key), **res})

    for arm in ARMS:
        for fseed in fit_seeds:
            fit_key = f"{arm}_{int(fseed)}"
            params = fits[fit_key]
            jit_step = chain_rollout_mod._make_jit_step(params)
            if "h0" in params:
                h0 = jnp.asarray(params["h0"], dtype=jnp.float32)
            else:
                init_p = memory_fit_mod.init_memory_params(int(fseed))
                h0 = jnp.asarray(init_p["h0"], dtype=jnp.float32)

            for key, world in cases_list:
                _, d, _, _ = key
                res = _rollout_neural_policy(
                    world,
                    d,
                    jit_step,
                    h0,
                    branch_clock_mod,
                    branch_env_mod,
                )
                traces.append({"policy": fit_key, "key": list(key), **res})

    if any(not bool(t["replay_ok"]) for t in traces):
        raise ValueError("action replay mismatch")

    manifest: Dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "seed": int(seed),
        "n": int(n),
        "delays": [int(d) for d in delays],
        "fit_seeds": [int(s) for s in fit_seeds],
        "policies": list(RULE_MODES) + list(expected_keys),
        "cases_count": len(cases_list),
        "traces_count": len(traces),
        "replay_ok_count": sum(1 for t in traces if t["replay_ok"]),
        "fingerprints": {
            "inputs_sha256": _fingerprint_dict(archived_inputs),
            "cases_count": len(cases_list),
            "fit_keys": list(expected_keys),
        },
    }
    return {
        "manifest": manifest,
        "traces": traces,
        "inputs": archived_inputs,
    }


def _write_outputs(out_dir: Path, result: Dict[str, Any]) -> None:
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists (no overwrites): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)

    (out_dir / "manifest.json").write_text(
        json.dumps(result["manifest"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with gzip.open(out_dir / "traces.jsonl.gz", "wt", encoding="utf-8") as fh:
        for row in result["traces"]:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    with gzip.open(out_dir / "inputs.jsonl.gz", "wt", encoding="utf-8") as fh:
        for row in result["inputs"]:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=EXPERIMENT_ID)
    parser.add_argument("--root", type=Path, required=True, help="Directory with J395 fitted params")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--held-out", action="store_true", required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)

    import jax

    jax.config.update("jax_default_matmul_precision", "highest")
    fits = _load_revise_fit().load_all(args.root)
    hashes = {k: read_action.param_fingerprint(p) for k, p in fits.items()}
    result = rollout(fits=fits, seed=HELD_OUT_SEED, n=HELD_OUT_N, delays=HELD_OUT_DELAYS)
    result["manifest"]["fingerprints"]["params"] = hashes
    _write_outputs(args.out, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
