"""J428-dense-run: Closed-loop dense orthogonal view evaluation for J425 fits.

Compares frozen J425 ``rotated`` vs ``identity`` checkpoints (seeds 2901, 2902,
2903) on fresh J422 memory worlds (428000..428031) across both ``raw`` and
``dense`` observation views.

Uses ``feedback_eval.run_memory_episode`` with arm ``"feedback"`` and wrapped
``encode_fn`` / ``step_fn`` to apply ``dense_view.apply`` at the observation
interface and record post-update 32-float hidden states and top1-top2 logit
margins per step.

All sibling ``experiments.*`` and ``jepa_play.read_action`` imports are lazy
so this module can be tested with DEV mocks without loading other workers.

CLI:
    python -m experiments.dense_run --rotated DIR --identity DIR --out NEW_JSONL --held-out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import jax
import numpy as np

EXPERIMENT_ID: str = "J428-dense-run"
HELD_OUT_SEEDS: Tuple[int, ...] = tuple(range(428000, 428032))
FIT_SEEDS: Tuple[int, ...] = (2901, 2902, 2903)
DELAYS: Tuple[int, ...] = (1, 2, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
VIEWS: Tuple[str, ...] = ("raw", "dense")
INTERNAL_ARM: str = "feedback"


def _get_coordinate_fit():
    from experiments import coordinate_fit

    return coordinate_fit


def _get_dense_view():
    from experiments import dense_view

    return dense_view


def _get_feedback_batch():
    from experiments import feedback_batch

    return feedback_batch


def _get_feedback_eval():
    from experiments import feedback_eval

    return feedback_eval


def _get_memory_world():
    from experiments import memory_world

    return memory_world


def _get_read_action():
    from jepa_play import read_action

    return read_action


def _load_manifest(root: Path) -> Dict[str, Any]:
    manifest_path = Path(root) / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def load_and_validate_roots(
    rotated_dir: Path | str,
    identity_dir: Path | str,
    *,
    load_all_fn: Optional[Callable[[Path], Mapping[str, Mapping[str, jax.Array]]]] = None,
) -> Dict[str, Dict[str, jax.Array]]:
    """Load and validate J425 rotated and identity directories.

    Checks:
      - both manifests exist and are marked ``frozen: True``
      - rotated manifest has ``identity: False``
      - identity manifest has ``identity: True``
      - ``initial_fingerprint`` matches across rotated and identity for each seed
      - returns flat dict keyed by ``rotated_<seed>`` and ``identity_<seed>``.
    """
    rot_path = Path(rotated_dir)
    id_path = Path(identity_dir)

    rot_manifest = _load_manifest(rot_path)
    id_manifest = _load_manifest(id_path)

    if rot_manifest.get("frozen") is not True:
        raise ValueError(f"Rotated manifest is not marked frozen: {rot_path}")
    if id_manifest.get("frozen") is not True:
        raise ValueError(f"Identity manifest is not marked frozen: {id_path}")

    if rot_manifest.get("identity") is not False:
        raise ValueError(
            f"Rotated manifest must have identity=False, got {rot_manifest.get('identity')!r}"
        )
    if id_manifest.get("identity") is not True:
        raise ValueError(
            f"Identity manifest must have identity=True, got {id_manifest.get('identity')!r}"
        )

    rot_ckpts = rot_manifest.get("checkpoints", {})
    id_ckpts = id_manifest.get("checkpoints", {})
    for seed in FIT_SEEDS:
        key = f"rotated_{seed}"
        if key not in rot_ckpts or key not in id_ckpts:
            raise ValueError(f"Missing checkpoint entry {key!r} in manifest(s)")
        rot_init = rot_ckpts[key].get("initial_fingerprint")
        id_init = id_ckpts[key].get("initial_fingerprint")
        if not rot_init or rot_init != id_init:
            raise ValueError(
                f"Initial fingerprint mismatch for seed {seed}: "
                f"rotated={rot_init!r} vs identity={id_init!r}"
            )

    loader = load_all_fn if load_all_fn is not None else _get_coordinate_fit().load_all
    rot_loaded = loader(rot_path)
    id_loaded = loader(id_path)

    policies: Dict[str, Dict[str, jax.Array]] = {}
    for seed in FIT_SEEDS:
        src_key = f"rotated_{seed}"
        if src_key not in rot_loaded:
            raise ValueError(f"Missing loaded rotated policy {src_key!r}")
        if src_key not in id_loaded:
            raise ValueError(f"Missing loaded identity policy {src_key!r}")
        policies[f"rotated_{seed}"] = dict(rot_loaded[src_key])
        policies[f"identity_{seed}"] = dict(id_loaded[src_key])
    return policies


def logit_margin(logits: Any) -> float:
    """Return top1 - top2 margin from a 1D logits vector."""
    arr = np.asarray(logits, dtype=np.float32).reshape(-1)
    if arr.size < 2:
        raise ValueError(f"Expected at least 2 logits, got size {arr.size}")
    top2 = np.partition(arr, -2)[-2:]
    return float(top2[1] - top2[0])


def run_eval(
    policies: Mapping[str, Mapping[str, jax.Array]],
    *,
    out_path: Path | str,
    seeds: Iterable[int] = HELD_OUT_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    modes: Optional[Sequence[str]] = None,
    views: Sequence[str] = VIEWS,
    step_fn: Optional[Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]] = None,
    encode_fn: Optional[Callable[[np.ndarray, Optional[int], str], np.ndarray]] = None,
    matrix_fn: Optional[Callable[[int], np.ndarray]] = None,
    apply_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
) -> int:
    """Run closed-loop dense-view evaluation and write flat JSONL rows.

    Refuses to overwrite an existing ``out_path``.
    Returns total number of rows written.
    """
    if not policies:
        raise ValueError("policies must be non-empty")

    out_file = Path(out_path)
    if out_file.exists():
        raise FileExistsError(f"Output file already exists: {out_file}")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    feedback_eval = _get_feedback_eval()
    if step_fn is None:
        read_action = _get_read_action()
        step_fn = jax.jit(read_action.step)
    if encode_fn is None:
        encode_fn = _get_feedback_batch().encode
    if modes is None:
        modes = _get_memory_world().MODES
    if matrix_fn is None or apply_fn is None:
        dense_view = _get_dense_view()
        if matrix_fn is None:
            matrix_fn = dense_view.matrix
        if apply_fn is None:
            apply_fn = dense_view.apply

    seed_list = [int(s) for s in seeds]
    row_count = 0

    with jax.default_matmul_precision("highest"):
        with out_file.open("x", encoding="utf-8") as f_out:
            for seed in seed_list:
                mat = np.asarray(matrix_fn(seed), dtype=np.float32)
                for policy_name in sorted(policies.keys()):
                    params = policies[policy_name]
                    for delay in delays:
                        for order in orders:
                            for goal in goals:
                                for mode in modes:
                                    for view in views:
                                        if view not in VIEWS:
                                            raise ValueError(
                                                f"Unknown view {view!r}, expected one of {VIEWS}"
                                            )
                                        states: List[List[float]] = []
                                        margins: List[float] = []

                                        def _wrapped_encode(
                                            obs: np.ndarray,
                                            prev_action: Optional[int],
                                            arm: str,
                                            _view: str = view,
                                            _mat: np.ndarray = mat,
                                        ) -> np.ndarray:
                                            enc = np.asarray(
                                                encode_fn(obs, prev_action, arm),
                                                dtype=np.float32,
                                            )
                                            if _view == "dense":
                                                return np.asarray(
                                                    apply_fn(enc, _mat),
                                                    dtype=np.float32,
                                                )
                                            return enc

                                        def _wrapped_step(
                                            p: Mapping[str, jax.Array],
                                            x: jax.Array,
                                            h: jax.Array,
                                            _states: List[List[float]] = states,
                                            _margins: List[float] = margins,
                                        ) -> Any:
                                            out = step_fn(p, x, h)
                                            st = np.asarray(
                                                out.state, dtype=np.float32
                                            ).reshape(-1)
                                            _states.append(
                                                [float(v) for v in st.tolist()]
                                            )
                                            _margins.append(logit_margin(out.logits))
                                            return out

                                        ep = feedback_eval.run_memory_episode(
                                            policy_name=policy_name,
                                            arm=INTERNAL_ARM,
                                            seed=seed,
                                            delay=int(delay),
                                            order=int(order),
                                            goal=int(goal),
                                            mode=str(mode),
                                            params=params,
                                            step_fn=_wrapped_step,
                                            encode_fn=_wrapped_encode,
                                        )
                                        row = {
                                            "policy": str(ep["policy"]),
                                            "seed": int(ep["seed"]),
                                            "delay": int(ep["delay"]),
                                            "order": int(ep["order"]),
                                            "goal": int(ep["goal"]),
                                            "mode": str(ep["mode"]),
                                            "view": str(view),
                                            "actions": [int(a) for a in ep["actions"]],
                                            "outcomes": [int(o) for o in ep["outcomes"]],
                                            "invalid": int(ep["invalid"]),
                                            "reads": int(ep["reads"]),
                                            "scans": int(ep["scans"]),
                                            "at_goal": bool(ep["at_goal"]),
                                            "success": bool(ep["success"]),
                                            "unsupported_answer": bool(
                                                ep["unsupported_answer"]
                                            ),
                                            "states": states,
                                            "margins": margins,
                                        }
                                        f_out.write(json.dumps(row) + "\n")
                                        row_count += 1
    return row_count


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J428-dense-run CLI")
    parser.add_argument(
        "--rotated",
        type=Path,
        required=True,
        help="Directory containing J425 rotated checkpoints and manifest.json",
    )
    parser.add_argument(
        "--identity",
        type=Path,
        required=True,
        help="Directory containing J425 identity checkpoints and manifest.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output JSONL file path (must not exist)",
    )
    parser.add_argument(
        "--held-out",
        action="store_true",
        required=True,
        help="Evaluate on held-out seeds 428000..428031",
    )
    args = parser.parse_args(argv)
    policies = load_and_validate_roots(args.rotated, args.identity)
    run_eval(policies, out_path=args.out, seeds=HELD_OUT_SEEDS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
