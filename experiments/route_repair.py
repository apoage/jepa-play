"""J411-route-repair: Frozen closed-loop route-repair intervention diagnostic.

Evaluates frozen J407 joint controllers under three conditions on the J408 memory
grid:
  - ``none``: baseline unforced rollout (must match archived ``main``).
  - ``before``: force selective prefix for ``t < delay + 3`` (model chooses fork).
  - ``through``: force selective prefix for ``t <= delay + 3`` (includes fork).

On every step, the recurrent state is updated strictly from actual observations
and the model's proposed action is recorded separately from the executed action.
No training, optimizer steps, or J410-J412 imports at module load time.

CLI:
  python -m experiments.route_repair --root FIT_DIR --archive J408_EVAL_DIR --out NEW_DIR --held-out
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments.memory_eval import (
    DELAYS,
    GOALS,
    ORDERS,
    _check_evidence,
    _make_jitted_step,
)
from experiments.memory_script import MEM_REPLY_SLOT
from experiments.memory_world import MODES, MemoryEnv, make_world

EXPERIMENT_ID: str = "J411-route-repair"
CONDITIONS: Tuple[str, ...] = ("none", "before", "through")
DEFAULT_HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(408100, 408132))
ARMS: Tuple[str, ...] = ("plain", "stable")
DEFAULT_FIT_SEEDS: Tuple[int, ...] = (2901, 2902, 2903)
BASELINE_KEYS: Tuple[str, ...] = (
    "actions",
    "outcomes",
    "success",
    "unsupported_answer",
    "reads",
    "scans",
)


def _load_joint_fit() -> Any:
    return importlib.import_module("experiments.joint_fit")


def _load_route_trace() -> Any:
    return importlib.import_module("experiments.route_trace")


def _expected_policies(fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS) -> Tuple[str, ...]:
    return tuple(f"{arm}_{int(seed)}" for arm in ARMS for seed in fit_seeds)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_selective_prefix(selective_actions: Sequence[int], delay: int) -> int:
    """Return fork step index (delay + 3) after checking selective prefix length."""
    fork_step = int(delay) + 3
    if len(selective_actions) <= fork_step:
        raise ValueError(
            f"Selective action trace too short for delay={delay}: "
            f"len={len(selective_actions)} <= fork_step={fork_step}"
        )
    return fork_step


def run_episode(
    *,
    condition: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    params: Mapping[str, jax.Array],
    selective_actions: Sequence[int],
    jitted_step: Any = None,
) -> Dict[str, Any]:
    """Run one closed-loop episode under ``none``, ``before``, or ``through``.

    The recurrent state is updated on every step strictly from actual
    observations (no metadata or forced-action inputs). Both ``proposed_actions``
    and executed ``actions`` are recorded.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition {condition!r}; expected one of {CONDITIONS}")

    fork_step = _validate_selective_prefix(selective_actions, delay)
    if jitted_step is None:
        jitted_step = _make_jitted_step()

    world = make_world(seed=int(seed), delay=int(delay), order=int(order), goal=int(goal), mode=mode)
    env = MemoryEnv(world)
    obs = env.reset()
    state = params["h0"]

    actions: List[int] = []
    proposed_actions: List[int] = []
    outcomes: List[int] = []
    replies: List[bool] = []
    nodes_after: List[int] = []
    min_margin: Optional[float] = None

    done = False
    t = 0
    while not done:
        out = jitted_step(params, jnp.asarray(obs, dtype=jnp.float32), state)
        state = out.state
        proposed = int(np.asarray(out.action))
        margin = float(np.asarray(out.margin))
        if min_margin is None or margin < min_margin:
            min_margin = margin

        if condition == "before" and t < fork_step:
            action = int(selective_actions[t])
        elif condition == "through" and t <= fork_step:
            action = int(selective_actions[t])
        else:
            action = proposed

        obs, outcome, done = env.step(action)
        proposed_actions.append(proposed)
        actions.append(action)
        outcomes.append(int(outcome))
        replies.append(bool(obs[MEM_REPLY_SLOT] > 0.5))
        nodes_after.append(int(env._cursor_node))
        t += 1

    terminated_by = env._terminated_by
    success, unsupported_answer, error_reason = _check_evidence(
        mode=mode,
        order=int(order),
        goal=int(goal),
        actions=actions,
        outcomes=outcomes,
        replies=replies,
        nodes_after=nodes_after,
        terminated_by=terminated_by,
        reads=int(env.reads),
        scans=int(env.scans),
        invalid=int(env.invalid),
        at_goal=bool(env.at_goal),
    )

    return {
        "actions": actions,
        "proposed_actions": proposed_actions,
        "outcomes": outcomes,
        "success": bool(success),
        "unsupported_answer": bool(unsupported_answer),
        "reads": int(env.reads),
        "scans": int(env.scans),
        "invalid": int(env.invalid),
        "at_goal": bool(env.at_goal),
        "terminated_by": terminated_by,
        "error_reason": error_reason,
        "min_margin": min_margin,
    }


def _check_baseline_match(
    actual: Mapping[str, Any],
    archived_main: Mapping[str, Any],
    context: str,
) -> None:
    for key in BASELINE_KEYS:
        if actual.get(key) != archived_main.get(key):
            raise ValueError(
                f"Baseline mismatch for {context} field {key!r}: "
                f"got {actual.get(key)!r}, archived {archived_main.get(key)!r}"
            )


def evaluate_pair(
    *,
    policy: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    params: Mapping[str, jax.Array],
    main_ref: Mapping[str, Any],
    selective_ref: Mapping[str, Any],
    jitted_step: Any = None,
    check_baseline: bool = True,
) -> Dict[str, Any]:
    """Evaluate ``none``, ``before``, and ``through`` for one archived episode pair."""
    if jitted_step is None:
        jitted_step = _make_jitted_step()

    selective_actions = selective_ref["actions"]
    results: Dict[str, Dict[str, Any]] = {}
    for cond in CONDITIONS:
        results[cond] = run_episode(
            condition=cond,
            seed=int(seed),
            delay=int(delay),
            order=int(order),
            goal=int(goal),
            mode=mode,
            params=params,
            selective_actions=selective_actions,
            jitted_step=jitted_step,
        )

    if check_baseline:
        ctx = f"{policy} (seed={seed}, delay={delay}, order={order}, goal={goal}, mode={mode})"
        _check_baseline_match(results["none"], main_ref, ctx)

    return {
        "policy": policy,
        "seed": int(seed),
        "delay": int(delay),
        "order": int(order),
        "goal": int(goal),
        "mode": mode,
        "none": results["none"],
        "before": results["before"],
        "through": results["through"],
        "selective": dict(selective_ref),
    }


def evaluate_policy(
    *,
    policy: str,
    params: Mapping[str, jax.Array],
    pairs: Mapping[Tuple[int, int, int, int, str], Mapping[str, Mapping[str, Any]]],
    jitted_step: Any = None,
    check_baseline: bool = True,
) -> List[Dict[str, Any]]:
    """Evaluate all episode pairs for a single frozen policy."""
    if jitted_step is None:
        jitted_step = _make_jitted_step()

    rows: List[Dict[str, Any]] = []
    for key in sorted(pairs.keys()):
        seed, delay, order, goal, mode = key
        pair = pairs[key]
        rows.append(
            evaluate_pair(
                policy=policy,
                seed=int(seed),
                delay=int(delay),
                order=int(order),
                goal=int(goal),
                mode=mode,
                params=params,
                main_ref=pair["main"],
                selective_ref=pair["selective"],
                jitted_step=jitted_step,
                check_baseline=check_baseline,
            )
        )
    return rows


def _check_archive_summary(archive_dir: Path, expected_policies: Sequence[str]) -> Dict[str, Any]:
    """Validate and fingerprint J408 archive summary.json."""
    summary_path = archive_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing J408 archive summary: {summary_path}")

    summary_hash = _sha256_file(summary_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    memory_section = summary.get("memory")
    if summary.get("experiment_id") != "J408-joint-eval" or not isinstance(memory_section, Mapping):
        raise ValueError("Invalid J408 summary")
    if isinstance(memory_section, Mapping):
        missing = [p for p in expected_policies if p not in memory_section]
        if missing:
            raise ValueError(f"J408 summary.json missing memory policies: {missing}")

    return {
        "params": summary["fingerprints"]["params"],
        "summary_path": str(summary_path),
        "summary_sha256": summary_hash,
        "experiment_id": summary.get("experiment_id"),
    }


def run_route_repair(
    *,
    root: Path,
    archive: Path,
    out_dir: Path,
    seeds: Sequence[int] = DEFAULT_HELD_OUT_SEEDS,
    fit_seeds: Sequence[int] = DEFAULT_FIT_SEEDS,
    held_out: bool = True,
) -> Dict[str, Any]:
    """Run full J411 route-repair evaluation and write rows.jsonl.gz + manifest.json."""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    joint_fit = _load_joint_fit()
    route_trace = _load_route_trace()

    expected_policies = _expected_policies(fit_seeds)
    summary_info = _check_archive_summary(archive, expected_policies)

    fits = joint_fit.load_all(root)
    missing_fits = [p for p in expected_policies if p not in fits]
    if missing_fits:
        raise ValueError(f"Loaded fits missing expected policies: {missing_fits}")

    from jepa_play import read_action
    hashes = {k: read_action.param_fingerprint(v) for k, v in fits.items()}
    if hashes != summary_info["params"]:
        raise ValueError("J408 parameter fingerprint mismatch")
    jitted_step = _make_jitted_step()
    rows_path = out_dir / "rows.jsonl.gz"
    policy_hashes: Dict[str, str] = {}
    total_rows = 0

    with jax.default_matmul_precision("highest"):
        with gzip.open(rows_path, "wt", encoding="utf-8") as fh:
            for policy in expected_policies:
                trace_path = archive / "memory" / f"{policy}.jsonl"
                if not trace_path.is_file():
                    raise FileNotFoundError(f"Missing archived trace: {trace_path}")
                policy_hashes[policy] = _sha256_file(trace_path)

                pairs = route_trace.load_pairs(trace_path, seeds)
                rows = evaluate_policy(
                    policy=policy,
                    params=fits[policy],
                    pairs=pairs,
                    jitted_step=jitted_step,
                    check_baseline=True,
                )
                for row in rows:
                    fh.write(json.dumps(row, sort_keys=True) + "\n")
                total_rows += len(rows)

    manifest = {
        "experiment_id": EXPERIMENT_ID,
        "held_out": bool(held_out),
        "root": str(root),
        "archive": str(archive),
        "seeds": [int(s) for s in seeds],
        "delays": list(DELAYS),
        "orders": list(ORDERS),
        "goals": list(GOALS),
        "modes": list(MODES),
        "policies": list(expected_policies),
        "conditions": list(CONDITIONS),
        "rows_file": rows_path.name,
        "rows_sha256": _sha256_file(rows_path),
        "total_rows": total_rows,
        "archive_summary": summary_info,
        "archive_trace_sha256": policy_hashes,
        "matmul_precision": "highest",
        "training": False,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="J411 route-repair frozen diagnostic")
    parser.add_argument("--root", type=Path, required=True, help="J407 fit directory")
    parser.add_argument("--archive", type=Path, required=True, help="J408 eval archive directory")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--held-out", action="store_true", help="Run on held-out J408 seeds 408100..408131")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not args.held_out:
        parser.error("--held-out is required for J411-route-repair CLI")
    jax.config.update("jax_default_matmul_precision", "highest")
    run_route_repair(
        root=args.root,
        archive=args.archive,
        out_dir=args.out,
        seeds=DEFAULT_HELD_OUT_SEEDS,
        held_out=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
