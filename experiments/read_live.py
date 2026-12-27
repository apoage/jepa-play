"""J590-read-live: Closed-loop evaluation and scoring of learned read cell.

Loads fitted ``normal`` and ``shuffled`` checkpoints from
``FIT/{normal,shuffled}/rotated_290{1,2,3}.npz``, validates each with
``experiments.read_cell.validate``, verifies identical frozen base/writer
parameters across the ``normal`` and ``shuffled`` fits, and evaluates all four
arms (``normal``, ``reverse``, ``erased``, ``shuffled``) with ``jax.jit`` and
static ``arm`` via ``experiments.late_live.run_eval``.

Writes ``OUT/{arm}/episodes.jsonl`` (refusing to overwrite non-empty outputs)
and ``OUT/scores.json`` with keys ``contrast``, ``shuffled``, and ``passed``.
Reuses ``experiments.contrast_score.score_root`` for the three contrast arms
and runs ``experiments.live_contract.score`` separately for ``shuffled``.

All sibling ``experiments.*`` imports are lazy for mock testing.

CLI:
    python -m experiments.read_live --fit FIT --out OUT
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

EXPERIMENT_ID: str = "J590-read-live"
EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
TEST_SEEDS: Tuple[int, ...] = tuple(range(589000, 589032))
ARMS: Tuple[str, ...] = ("normal", "reverse", "erased", "shuffled")
CONTRAST_ARMS: Tuple[str, ...] = ("normal", "reverse", "erased")
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
VARIANTS: Tuple[str, ...] = ("early", "late", "never")
THRESHOLD_BY_DELAY: Dict[int, int] = {1: 29, 3: 26}
MIN_SHUFFLED_GAIN: int = 15
READ_KEYS: Tuple[str, ...] = ("read_map",)


def _get_read_cell() -> Any:
    from experiments import read_cell

    return read_cell


def _get_late_live() -> Any:
    from experiments import late_live

    return late_live


def _get_contrast_score() -> Any:
    from experiments import contrast_score

    return contrast_score


def _get_live_contract() -> Any:
    from experiments import live_contract

    return live_contract


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory exists and is not empty: {out_dir}"
            )


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing episodes file: {path}")
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_no}: {exc}") from exc
            if not isinstance(rec, dict):
                raise ValueError(f"Expected JSON object in {path}:{line_no}")
            records.append(rec)
    if not records:
        raise ValueError(f"Empty episodes file: {path}")
    return records


def load_policy(path: Path) -> Dict[str, jax.Array]:
    """Safely load a flat NPZ checkpoint and validate via ``read_cell.validate``."""
    npz_path = Path(path)
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as data:
        params: Dict[str, jax.Array] = {
            key: jnp.asarray(np.asarray(data[key]))
            for key in sorted(data.files)
        }

    read_cell = _get_read_cell()
    read_cell.validate(params)
    return params


def load_fit_policies(
    fit_dir: Path | str,
    *,
    kind: str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
) -> Dict[str, Dict[str, jax.Array]]:
    """Load all expected checkpoints from ``fit_dir / kind``."""
    kind_dir = Path(fit_dir) / kind
    if not kind_dir.is_dir():
        raise FileNotFoundError(f"Fit directory not found: {kind_dir}")

    policies: Dict[str, Dict[str, jax.Array]] = {}
    for name in expected_names:
        policies[str(name)] = load_policy(kind_dir / f"{name}.npz")
    return policies


def verify_same_base(
    normal_policies: Mapping[str, Mapping[str, jax.Array]],
    shuffled_policies: Mapping[str, Mapping[str, jax.Array]],
) -> None:
    """Raise ``ValueError`` if ``normal`` and ``shuffled`` fits do not share the same base."""
    normal_names = set(normal_policies.keys())
    shuffled_names = set(shuffled_policies.keys())
    if normal_names != shuffled_names:
        raise ValueError(
            f"Policy mismatch between normal and shuffled fits: "
            f"normal={sorted(normal_names)}, shuffled={sorted(shuffled_names)}"
        )

    for name in sorted(normal_names):
        n_params = normal_policies[name]
        s_params = shuffled_policies[name]
        n_keys = set(n_params.keys()) - set(READ_KEYS)
        s_keys = set(s_params.keys()) - set(READ_KEYS)
        if n_keys != s_keys:
            raise ValueError(
                f"Base key mismatch for policy {name!r}: "
                f"missing={sorted(n_keys - s_keys)}, extra={sorted(s_keys - n_keys)}"
            )
        for key in sorted(n_keys):
            n_arr = np.asarray(n_params[key])
            s_arr = np.asarray(s_params[key])
            if n_arr.shape != s_arr.shape or n_arr.dtype != s_arr.dtype:
                raise ValueError(
                    f"Base array shape/dtype mismatch for policy {name!r} key {key!r}: "
                    f"normal=({n_arr.shape}, {n_arr.dtype}), "
                    f"shuffled=({s_arr.shape}, {s_arr.dtype})"
                )
            if not np.array_equal(n_arr, s_arr):
                raise ValueError(
                    f"Base parameter mismatch for policy {name!r} key {key!r} "
                    f"between normal and shuffled fits"
                )


def make_arm_step(
    arm: str,
) -> Callable[[Mapping[str, jax.Array], jax.Array, jax.Array], Any]:
    """Build a ``jax.jit``-compiled step function with static ``arm``."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")
    read_cell = _get_read_cell()

    def _step(
        params: Mapping[str, jax.Array],
        observation: jax.Array,
        state: jax.Array,
    ) -> Any:
        return read_cell.step(params, observation, state, arm=arm)

    return jax.jit(_step)


def _score_shuffled(
    records: Sequence[Mapping[str, Any]],
    *,
    seeds: Sequence[int],
    policies: Sequence[str],
    threshold_by_delay: Mapping[int, int] = THRESHOLD_BY_DELAY,
) -> Dict[str, Any]:
    live_contract = _get_live_contract()
    score_d1 = live_contract.score(
        records,
        seeds=seeds,
        policies=policies,
        threshold=int(threshold_by_delay[1]),
    )
    score_d3 = live_contract.score(
        records,
        seeds=seeds,
        policies=policies,
        threshold=int(threshold_by_delay[3]),
    )
    results: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for policy in policies:
        results[policy] = {
            "1": score_d1["results"][policy]["1"],
            "3": score_d3["results"][policy]["3"],
        }
    return {
        "results": results,
        "passed_by_delay": {
            "1": bool(score_d1["passed_by_delay"]["1"]),
            "3": bool(score_d3["passed_by_delay"]["3"]),
        },
        "thresholds": {str(k): int(v) for k, v in threshold_by_delay.items()},
    }


def score_live(
    out_dir: Path | str,
    *,
    seeds: Sequence[int] = TEST_SEEDS,
    policies: Sequence[str] = EXPECTED_POLICIES,
    threshold_by_delay: Mapping[int, int] = THRESHOLD_BY_DELAY,
    min_shuffled_gain: int = MIN_SHUFFLED_GAIN,
) -> Dict[str, Any]:
    """Score contrast arms via ``contrast_score.score_root`` and ``shuffled`` separately."""
    out_path = Path(out_dir)
    policy_list = sorted(str(p) for p in policies)
    seed_list = [int(s) for s in seeds]

    contrast_score = _get_contrast_score()
    contrast_report = contrast_score.score_root(
        out_path,
        seeds=seed_list,
        policies=policy_list,
        arms=CONTRAST_ARMS,
        threshold_by_delay=threshold_by_delay,
    )

    shuf_records = _load_jsonl(out_path / "shuffled" / "episodes.jsonl")
    shuf_report = _score_shuffled(
        shuf_records,
        seeds=seed_list,
        policies=policy_list,
        threshold_by_delay=threshold_by_delay,
    )

    shuffled_gains: Dict[str, Dict[str, int]] = {}
    shuffled_gain_ok = True
    for policy in policy_list:
        shuffled_gains[policy] = {}
        for delay in DELAYS:
            d_key = str(delay)
            norm_late = int(contrast_report["results"]["normal"][policy][d_key]["late"]["successes"])
            shuf_late = int(shuf_report["results"][policy][d_key]["late"]["successes"])
            gain = norm_late - shuf_late
            shuffled_gains[policy][d_key] = gain
            if gain < int(min_shuffled_gain):
                shuffled_gain_ok = False

    shuf_report["gains_vs_normal_late"] = shuffled_gains
    shuf_report["min_gain"] = int(min_shuffled_gain)
    shuf_report["gain_passed"] = shuffled_gain_ok

    passed = bool(contrast_report["passed"]) and shuffled_gain_ok
    return {
        "contrast": contrast_report,
        "shuffled": shuf_report,
        "passed": passed,
    }


def run_live(
    fit_dir: Path | str,
    *,
    out_dir: Path | str,
    expected_names: Sequence[str] = EXPECTED_POLICIES,
    arms: Sequence[str] = ARMS,
    seeds: Iterable[int] = TEST_SEEDS,
    delays: Sequence[int] = DELAYS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
    variants: Sequence[str] = VARIANTS,
    threshold_by_delay: Mapping[int, int] = THRESHOLD_BY_DELAY,
    min_shuffled_gain: int = MIN_SHUFFLED_GAIN,
) -> Dict[str, Any]:
    """Run closed-loop J590 evaluation across all arms and write ``OUT/scores.json``."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)

    for arm in arms:
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}")

    normal_policies = load_fit_policies(fit_dir, kind="normal", expected_names=expected_names)
    shuffled_policies = load_fit_policies(fit_dir, kind="shuffled", expected_names=expected_names)
    verify_same_base(normal_policies, shuffled_policies)

    late_live = _get_late_live()
    seed_list = [int(s) for s in seeds]
    out_path.mkdir(parents=True, exist_ok=True)

    counts: Dict[str, int] = {}
    for arm in arms:
        arm_str = str(arm)
        step_fn = make_arm_step(arm_str)
        arm_policies = shuffled_policies if arm_str == "shuffled" else normal_policies
        arm_dir = out_path / arm_str
        counts[arm_str] = int(
            late_live.run_eval(
                arm_policies,
                out_dir=arm_dir,
                seeds=seed_list,
                delays=delays,
                orders=orders,
                goals=goals,
                variants=variants,
                step_fn=step_fn,
            )
        )

    scores = score_live(
        out_path,
        seeds=seed_list,
        policies=list(expected_names),
        threshold_by_delay=threshold_by_delay,
        min_shuffled_gain=min_shuffled_gain,
    )
    scores_path = out_path / "scores.json"
    scores_path.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"counts": counts, "scores": scores, "scores_path": str(scores_path)}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.read_live",
        description=f"{EXPERIMENT_ID} closed-loop learned read evaluation and scoring.",
    )
    parser.add_argument(
        "--fit",
        type=Path,
        required=True,
        help="Fit directory containing normal/ and shuffled/ rotated_2901..2903.npz.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for {arm}/episodes.jsonl and scores.json.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)
    result = run_live(args.fit, out_dir=args.out)
    counts = result["counts"]
    summary = ", ".join(f"{arm}={count}" for arm, count in counts.items())
    print(f"wrote read_live episodes to {args.out}: {summary}; passed={result['scores']['passed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
