"""J333-plan-swap: Secondary causal intervention on J331 fresh live transfer worlds.

Tests whether the copied recurrent coordinate ``h[1]`` still mediates neural
action choice at the fork after training, by swapping ONLY ``h[1]``, ONLY
``h[0]``, the full state, or nothing between matched ``keep`` vs ``flip``
histories immediately before processing the fork observation.

CLI (exclusive output directory, refuses overwrite):
    python -m experiments.plan_swap .data/j331/first --output .data/j333/first
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from experiments import revision_eval, revision_fit, revision_world, transplant_run
from experiments import transplant_score
from experiments.branch_env import INSPECT_0, INSPECT_1
from jepa_play import read_action

EXPERIMENT_ID: str = "J333-plan-swap"
FRESH_SEEDS: Tuple[int, ...] = tuple(range(330100, 330132))
ALL_DELAY_PAIRS: Tuple[Tuple[int, int], ...] = revision_eval.ALL_DELAY_PAIRS
ORDERS: Tuple[int, ...] = revision_eval.ORDERS
GOALS: Tuple[int, ...] = revision_eval.GOALS
FIT_SEEDS: Tuple[int, ...] = revision_fit.FIT_SEEDS
SWAP_MODES: Tuple[str, ...] = ("h1", "h0", "full", "identity")

MIN_ELIGIBLE_PER_FIT: int = 128
H1_MIN_REVERSAL_RATE: float = 0.80
H1_MIN_OVER_H0_PP: float = 0.50
FULL_REQUIRED_RATE: float = 1.00
IDENTITY_REQUIRED_RATE: float = 0.00

PairKey = Tuple[int, int, int, int, int, int]  # (fit_seed, seed, d1, d2, order, goal)


def _pair_key_str(d1: int, d2: int) -> str:
    return f"{d1},{d2}"


def _policy_name_for_fit(fit_seed: int) -> str:
    return f"fit_{int(fit_seed)}"


def _extract_fit_seed(policy: str) -> Optional[int]:
    if not isinstance(policy, str):
        return None
    if policy.startswith("fit_"):
        suffix = policy[4:]
        if suffix.isdigit():
            return int(suffix)
    return None


def _make_jitted_step() -> Callable[
    [Mapping[str, jax.Array], jax.Array, jax.Array], Any
]:
    @jax.jit
    def _step(
        params: Mapping[str, jax.Array],
        obs: jax.Array,
        state: jax.Array,
    ):
        return read_action.step(params, obs, state)

    return _step


def _h1_sign_pred(value: float) -> Optional[int]:
    """Map pre-fork h[1] scalar to predicted side: >0 -> 1, <0 -> 0, ==0 -> None."""
    if value > 0.0:
        return 1
    if value < 0.0:
        return 0
    return None


def _rollout_env_obs(
    seed: int,
    d1: int,
    d2: int,
    order: int,
    goal: int,
    mode: str,
    actions_through_fork: Sequence[int],
) -> List[np.ndarray]:
    """Re-create J313 world and return observations before each action up to fork inclusive."""
    world = revision_world.make_world(seed, d1, d2, order, goal, mode)
    env = revision_world.MemoryEnv(world)
    obs = env.reset()
    pre_obs: List[np.ndarray] = []
    for idx, act in enumerate(actions_through_fork):
        pre_obs.append(np.asarray(obs, dtype=np.float32))
        obs, _outcome, done = env.step(int(act))
        if done and idx < len(actions_through_fork) - 1:
            raise RuntimeError(
                f"Environment terminated early at step {idx} for "
                f"(seed={seed}, d1={d1}, d2={d2}, order={order}, goal={goal}, mode={mode})"
            )
    return pre_obs


def _swap_states(
    state_a: jax.Array,
    state_b: jax.Array,
    swap_mode: str,
) -> Tuple[jax.Array, jax.Array]:
    if swap_mode == "identity":
        return state_a, state_b
    if swap_mode == "full":
        return state_b, state_a
    if swap_mode == "h1":
        new_a = state_a.at[1].set(state_b[1])
        new_b = state_b.at[1].set(state_a[1])
        return new_a, new_b
    if swap_mode == "h0":
        new_a = state_a.at[0].set(state_b[0])
        new_b = state_b.at[0].set(state_a[0])
        return new_a, new_b
    raise ValueError(f"Unknown swap_mode {swap_mode!r}")


def _action_to_side(action: int) -> int:
    if action == INSPECT_0:
        return 0
    if action == INSPECT_1:
        return 1
    raise ValueError(f"Expected fork action INSPECT_0 or INSPECT_1, got {action}")


def load_pairs_from_traces(
    traces_path: Path,
    *,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    expected_seeds: Sequence[int] = FRESH_SEEDS,
    delay_pairs: Sequence[Tuple[int, int]] = ALL_DELAY_PAIRS,
    orders: Sequence[int] = ORDERS,
    goals: Sequence[int] = GOALS,
) -> Dict[PairKey, Dict[str, Dict[str, Any]]]:
    """Load and strictly validate keep/flip trace pairs with complete coverage and unique keys."""
    fit_set = {int(s) for s in fit_seeds}
    by_key: Dict[Tuple[int, int, int, int, int, int, str], Dict[str, Any]] = {}

    with Path(traces_path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            rec = json.loads(raw)
            fit_seed = _extract_fit_seed(rec.get("policy", ""))
            if fit_seed is None or fit_seed not in fit_set:
                continue
            mode = rec.get("mode")
            if mode not in ("keep", "flip"):
                continue
            if rec["policy"] != _policy_name_for_fit(fit_seed) or any(
                type(rec.get(k)) is not int for k in ("seed", "d1", "d2", "order", "goal")
            ):
                raise ValueError(f"Invalid trace factors at line {line_no}")
            transplant_score._validate_actions(rec.get("actions"))
            full_key = (
                fit_seed,
                int(rec["seed"]),
                int(rec["d1"]),
                int(rec["d2"]),
                int(rec["order"]),
                int(rec["goal"]),
                mode,
            )
            if full_key in by_key:
                raise RuntimeError(f"Duplicate trace key at line {line_no}: {full_key}")
            by_key[full_key] = rec

    pairs: Dict[PairKey, Dict[str, Dict[str, Any]]] = {}
    missing: List[Tuple[int, int, int, int, int, int, str]] = []
    for fit_seed in fit_seeds:
        for seed in expected_seeds:
            for d1, d2 in delay_pairs:
                for order in orders:
                    for goal in goals:
                        pkey: PairKey = (int(fit_seed), int(seed), int(d1), int(d2), int(order), int(goal))
                        k_key = (*pkey, "keep")
                        f_key = (*pkey, "flip")
                        if k_key not in by_key:
                            missing.append(k_key)
                        if f_key not in by_key:
                            missing.append(f_key)
                        if k_key in by_key and f_key in by_key:
                            pairs[pkey] = {
                                "keep": by_key[k_key],
                                "flip": by_key[f_key],
                            }

    if missing:
        raise RuntimeError(
            f"Incomplete trace coverage: {len(missing)} missing keep/flip entries; first={missing[0]}"
        )
    if len(by_key) != 2 * len(pairs):
        raise RuntimeError("Unexpected extra keep/flip trace")
    return pairs


def _check_eligible(
    rec_keep: Mapping[str, Any],
    rec_flip: Mapping[str, Any],
    d1: int,
    d2: int,
    order: int,
    goal: int,
) -> Tuple[bool, Tuple[int, ...], Tuple[int, ...]]:
    """Return (eligible, keep_demo_through_fork, flip_demo_through_fork)."""
    demo_keep = revision_world.demo_actions(d1, d2, order, goal, "keep")[:-1]
    demo_flip = revision_world.demo_actions(d1, d2, order, goal, "flip")[:-1]
    acts_keep = tuple(int(a) for a in rec_keep["actions"][: len(demo_keep)])
    acts_flip = tuple(int(a) for a in rec_flip["actions"][: len(demo_flip)])
    eligible = (acts_keep == demo_keep) and (acts_flip == demo_flip)
    return eligible, demo_keep, demo_flip


def evaluate_fit_rates(
    records: Sequence[Mapping[str, Any]],
    *,
    min_eligible: int = MIN_ELIGIBLE_PER_FIT,
) -> Dict[str, Any]:
    """Compute counts, rates, sign readability, and gate status for one set of pair records."""
    total_pairs = len(records)
    eligible_recs = [r for r in records if r["eligible"]]
    n_eligible = len(eligible_recs)

    rev_counts: Dict[str, int] = {m: 0 for m in SWAP_MODES}
    sign_both_correct = 0

    for r in eligible_recs:
        for m in SWAP_MODES:
            if r["reversals"][m]:
                rev_counts[m] += 1
        if r["h1_sign_both_correct"]:
            sign_both_correct += 1

    if n_eligible > 0:
        rev_rates = {m: rev_counts[m] / n_eligible for m in SWAP_MODES}
        sign_rate = sign_both_correct / n_eligible
    else:
        rev_rates = {m: None for m in SWAP_MODES}
        sign_rate = None

    if not n_eligible or n_eligible < min_eligible:
        status = "inconclusive"
        gate = False
    else:
        h1_ok = rev_rates["h1"] >= H1_MIN_REVERSAL_RATE
        diff_ok = (rev_counts["h1"] - rev_counts["h0"]) >= H1_MIN_OVER_H0_PP * n_eligible
        full_ok = rev_rates["full"] == FULL_REQUIRED_RATE
        id_ok = rev_rates["identity"] == IDENTITY_REQUIRED_RATE
        gate = bool(h1_ok and diff_ok and full_ok and id_ok)
        status = "pass" if gate else "fail"

    return {
        "total_pairs": total_pairs,
        "eligible_pairs": n_eligible,
        "reversal_counts": rev_counts,
        "reversal_rates": rev_rates,
        "h1_sign_both_correct_count": sign_both_correct,
        "h1_sign_both_correct_rate": sign_rate,
        "status": status,
        "gate": gate,
    }


def _summarize_records(
    records: Sequence[Mapping[str, Any]],
    *,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    delay_pairs: Sequence[Tuple[int, int]] = ALL_DELAY_PAIRS,
    min_eligible: int = MIN_ELIGIBLE_PER_FIT,
) -> Dict[str, Any]:
    per_fit: Dict[str, Dict[str, Any]] = {}
    per_delay: Dict[str, Dict[str, Any]] = {}
    per_fit_delay: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for fit_seed in fit_seeds:
        f_key = str(int(fit_seed))
        fit_recs = [r for r in records if int(r["fit_seed"]) == int(fit_seed)]
        per_fit[f_key] = evaluate_fit_rates(fit_recs, min_eligible=min_eligible)
        per_fit_delay[f_key] = {}
        for d1, d2 in delay_pairs:
            dp_key = _pair_key_str(d1, d2)
            fd_recs = [
                r for r in fit_recs if int(r["d1"]) == d1 and int(r["d2"]) == d2
            ]
            per_fit_delay[f_key][dp_key] = evaluate_fit_rates(fd_recs, min_eligible=0)

    for d1, d2 in delay_pairs:
        dp_key = _pair_key_str(d1, d2)
        d_recs = [
            r for r in records if int(r["d1"]) == d1 and int(r["d2"]) == d2
        ]
        per_delay[dp_key] = evaluate_fit_rates(d_recs, min_eligible=0)

    statuses = {v["status"] for v in per_fit.values()}
    if all(v["gate"] for v in per_fit.values()):
        overall_status = "pass"
        overall_gate = True
    elif "inconclusive" in statuses and "fail" not in statuses:
        overall_status = "inconclusive"
        overall_gate = False
    else:
        overall_status = "fail"
        overall_gate = False

    return {
        "experiment_id": EXPERIMENT_ID,
        "min_eligible_per_fit": min_eligible,
        "thresholds": {
            "h1_min_reversal_rate": H1_MIN_REVERSAL_RATE,
            "h1_min_over_h0_pp": H1_MIN_OVER_H0_PP,
            "full_required_rate": FULL_REQUIRED_RATE,
            "identity_required_rate": IDENTITY_REQUIRED_RATE,
        },
        "overall_status": overall_status,
        "overall_gate": overall_gate,
        "per_fit": per_fit,
        "per_delay": per_delay,
        "per_fit_delay": per_fit_delay,
    }


def run_plan_swap(
    models: Mapping[int, Mapping[str, jax.Array]],
    pairs: Mapping[PairKey, Mapping[str, Mapping[str, Any]]],
    *,
    fit_seeds: Sequence[int] = FIT_SEEDS,
    delay_pairs: Sequence[Tuple[int, int]] = ALL_DELAY_PAIRS,
    min_eligible: int = MIN_ELIGIBLE_PER_FIT,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run causal state-swap interventions on eligible matched keep/flip pairs.

    Verifies byte-level observation equality except at reply, fork equality,
    and exact action reproduction through fork using unbatched jitted FP32
    ``read_action.step`` from ``params['h0']``.
    """
    step_fn = _make_jitted_step()
    records: List[Dict[str, Any]] = []

    for pkey in sorted(pairs.keys()):
        fit_seed, seed, d1, d2, order, goal = pkey
        params = models[fit_seed]
        rec_keep = pairs[pkey]["keep"]
        rec_flip = pairs[pkey]["flip"]

        eligible, demo_keep, demo_flip = _check_eligible(
            rec_keep, rec_flip, d1, d2, order, goal
        )
        base_record: Dict[str, Any] = {
            "fit_seed": int(fit_seed),
            "seed": int(seed),
            "d1": int(d1),
            "d2": int(d2),
            "order": int(order),
            "goal": int(goal),
            "eligible": bool(eligible),
            "orig_actions": None,
            "intervened_actions": None,
            "reversals": None,
            "h1_pre_fork": None,
            "h1_sign_both_correct": None,
        }

        if not eligible:
            records.append(base_record)
            continue

        fork_idx = d1 + d2 + 5
        reply_idx = d1 + 4
        if len(demo_keep) != fork_idx + 1 or len(demo_flip) != fork_idx + 1:
            raise RuntimeError(f"Unexpected fork index {fork_idx} for pair {pkey}")

        obs_keep = _rollout_env_obs(seed, d1, d2, order, goal, "keep", demo_keep)
        obs_flip = _rollout_env_obs(seed, d1, d2, order, goal, "flip", demo_flip)

        for t in range(fork_idx + 1):
            if t == reply_idx:
                if np.array_equal(obs_keep[t], obs_flip[t]):
                    raise RuntimeError("Expected distinct replies")
                continue
            if obs_keep[t].tobytes() != obs_flip[t].tobytes():
                raise RuntimeError(
                    f"Observation mismatch at step {t} (non-reply) for pair {pkey}"
                )
        if not np.array_equal(obs_keep[fork_idx], obs_flip[fork_idx]):
            raise RuntimeError(f"Fork observation mismatch at step {fork_idx} for pair {pkey}")

        # Replay both histories through step fork_idx - 1 to obtain pre-fork states.
        state_keep = params["h0"]
        state_flip = params["h0"]
        for t in range(fork_idx):
            out_k = step_fn(params, jnp.asarray(obs_keep[t], dtype=jnp.float32), state_keep)
            out_f = step_fn(params, jnp.asarray(obs_flip[t], dtype=jnp.float32), state_flip)
            act_k = int(out_k.action)
            act_f = int(out_f.action)
            if act_k != demo_keep[t]:
                raise RuntimeError(
                    f"Replay mismatch (keep) at step {t} for pair {pkey}: {act_k} != {demo_keep[t]}"
                )
            if act_f != demo_flip[t]:
                raise RuntimeError(
                    f"Replay mismatch (flip) at step {t} for pair {pkey}: {act_f} != {demo_flip[t]}"
                )
            state_keep = out_k.state
            state_flip = out_f.state

        fork_obs_k = jnp.asarray(obs_keep[fork_idx], dtype=jnp.float32)
        fork_obs_f = jnp.asarray(obs_flip[fork_idx], dtype=jnp.float32)

        orig_out_k = step_fn(params, fork_obs_k, state_keep)
        orig_out_f = step_fn(params, fork_obs_f, state_flip)
        orig_k = int(orig_out_k.action)
        orig_f = int(orig_out_f.action)
        if orig_k != demo_keep[fork_idx]:
            raise RuntimeError(
                f"Fork replay mismatch (keep) for pair {pkey}: {orig_k} != {demo_keep[fork_idx]}"
            )
        if orig_f != demo_flip[fork_idx]:
            raise RuntimeError(
                f"Fork replay mismatch (flip) for pair {pkey}: {orig_f} != {demo_flip[fork_idx]}"
            )

        intervened: Dict[str, Dict[str, int]] = {}
        reversals: Dict[str, bool] = {}
        for mode in SWAP_MODES:
            sk, sf = _swap_states(state_keep, state_flip, mode)
            new_k = int(step_fn(params, fork_obs_k, sk).action)
            new_f = int(step_fn(params, fork_obs_f, sf).action)
            intervened[mode] = {"keep": new_k, "flip": new_f}
            reversals[mode] = (new_k == orig_f) and (new_f == orig_k)

        h1_keep = float(state_keep[1])
        h1_flip = float(state_flip[1])
        pred_k = _h1_sign_pred(h1_keep)
        pred_f = _h1_sign_pred(h1_flip)
        side_k = _action_to_side(orig_k)
        side_f = _action_to_side(orig_f)
        h1_sign_both_correct = (pred_k == side_k) and (pred_f == side_f)

        base_record["orig_actions"] = {"keep": orig_k, "flip": orig_f}
        base_record["intervened_actions"] = intervened
        base_record["reversals"] = reversals
        base_record["h1_pre_fork"] = {"keep": h1_keep, "flip": h1_flip}
        base_record["h1_sign_both_correct"] = bool(h1_sign_both_correct)
        records.append(base_record)

    summary = _summarize_records(
        records,
        fit_seeds=fit_seeds,
        delay_pairs=delay_pairs,
        min_eligible=min_eligible,
    )
    return records, summary


def write_outputs(
    output_dir: Path,
    records: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
) -> None:
    """Write pairs.jsonl and summary.json into an exclusive output directory."""
    out = Path(output_dir)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out}")
    out.mkdir(parents=True, exist_ok=False)

    with (out / "pairs.jsonl").open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def run_cli(root: Path, output_dir: Path) -> Dict[str, Any]:
    """Load J331 fresh transfer fits, verify fingerprints, run plan swap, and save outputs."""
    root = Path(root)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {output_dir}")

    batch_hash = revision_fit.batch_hash(revision_fit.training_batch())
    models = revision_fit.load_frozen(
        root / "transfer",
        expected_batch_hash=batch_hash,
        **transplant_run.config("transfer"),
    )

    fresh_dir = root / "fresh" / "transfer"
    fresh_summary = json.loads((fresh_dir / "summary.json").read_text(encoding="utf-8"))
    expected_fp = fresh_summary["fingerprints"]["before"]
    actual_fp = {str(k): read_action.param_fingerprint(p) for k, p in models.items()}
    if fresh_summary["fingerprints"]["unchanged"] is not True or fresh_summary["fingerprints"]["after"] != expected_fp:
        raise RuntimeError("Fresh fingerprints changed")
    if actual_fp != expected_fp:
        raise RuntimeError(
            f"J331 fresh transfer fingerprint mismatch: expected={expected_fp}, actual={actual_fp}"
        )

    pairs = load_pairs_from_traces(fresh_dir / "traces.jsonl")
    records, summary = run_plan_swap(models, pairs)
    summary["fingerprints"] = actual_fp
    write_outputs(output_dir, records, summary)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="J331 run root (e.g. .data/j331/first)")
    parser.add_argument("--output", type=Path, required=True, help="Exclusive output directory")
    args = parser.parse_args(argv)
    with jax.default_matmul_precision("highest"):
        summary = run_cli(args.root, args.output)
    return 0 if summary["overall_gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
