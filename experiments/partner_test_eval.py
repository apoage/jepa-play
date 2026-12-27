"""Independent partner-swap test for frozen J606 JEPA checkpoints (J608).

Usage:
    python -m experiments.partner_test_eval --fit FIT --out OUT

Reads FIT/jepa/{seed}.npz (seeds 11, 12, 13) via ``predictive_eval.load_checkpoint``,
builds ``experiments.mixed_world.build`` test worlds 608000..608031 at delays 1/3
and layouts 0/1, swaps only the opposite preview with the next seed cyclically
(same order/layout/delay), and checks strict 2x2 nearest-neighbor matching in
both rows and columns against EMA-encoded ``mixed_world.mix_pair`` outcomes.
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import mixed_world, predictive_eval

ARM = "jepa"
MODEL_SEEDS = (11, 12, 13)
TEST_SEEDS = tuple(range(608000, 608032))
TEST_DELAYS = (1, 3)
TEST_LAYOUTS = (0, 1)

GATE_THRESHOLDS = {1: 29, 3: 26}
GATE_MARGIN_OVER_REPEATED = 15


def _load_predictive_model():
    return importlib.import_module("jepa_play.predictive")


def preview_position(layout: int, action: int) -> int:
    """Return sequence index of preview ``action`` (0 or 1) for ``layout``."""
    if layout not in (0, 1):
        raise ValueError(f"layout must be 0 or 1, got {layout}")
    if action not in (0, 1):
        raise ValueError(f"action must be 0 or 1, got {action}")
    # layout 0: [start, p0, p1, neutral0, ...]
    # layout 1: [neutral0, start, p0, p1, ...]
    return (1 + layout) + action


def build_partner_swap_cases(
    dataset: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Construct swapped histories and raw mixed outcomes for both actions.

    For each row ``i`` and action ``a in {0, 1}``, keep preview ``a`` fixed and
    replace only opposite preview ``1 - a`` with the opposite preview from the
    next seed cyclically with matching ``(order, layout, delay)``.
    """
    x = np.asarray(dataset["x"], dtype=np.float32)
    mask = np.asarray(dataset["mask"], dtype=bool)
    seed_arr = np.asarray(dataset["seed"], dtype=np.int32)
    delay_arr = np.asarray(dataset["delay"], dtype=np.int32)
    layout_arr = np.asarray(dataset["layout"], dtype=np.int32)
    order_arr = np.asarray(dataset["order"], dtype=np.int32)

    n, seq_len, dim = x.shape
    # Check the intervention against the visible marker independently of metadata.
    markers = np.all(x == np.eye(dim, dtype=np.float32)[2], axis=-1) & mask
    if not np.all(markers.sum(axis=1) == 1):
        raise ValueError("Expected one visible start marker per history")
    starts = markers.argmax(axis=1)
    if np.any(starts + 2 >= seq_len) or not np.all(
        mask[np.arange(n)[:, None], starts[:, None] + [1, 2]]
    ):
        raise ValueError("Start marker or previews disagree with layout")
    unique_seeds = sorted(int(s) for s in np.unique(seed_arr))
    if len(unique_seeds) < 2:
        raise ValueError("Need at least 2 distinct seeds for cyclic partner swap")
    next_seed_map = {
        unique_seeds[i]: unique_seeds[(i + 1) % len(unique_seeds)]
        for i in range(len(unique_seeds))
    }

    lookup: dict[tuple[int, int, int, int], int] = {}
    for idx in range(n):
        key = (
            int(seed_arr[idx]),
            int(delay_arr[idx]),
            int(layout_arr[idx]),
            int(order_arr[idx]),
        )
        if key in lookup:
            raise ValueError(f"Duplicate (seed, delay, layout, order) key: {key}")
        lookup[key] = idx

    for s, d, layout, order in lookup:
        if order not in (0, 1) or (s, d, layout, 1 - order) not in lookup:
            raise ValueError("Partner swaps require both orders for every world")

    x_changed = np.zeros((n, 2, seq_len, dim), dtype=np.float32)
    raw_orig = np.zeros((n, 2, dim), dtype=np.float32)
    raw_changed = np.zeros((n, 2, dim), dtype=np.float32)
    partner_seed = np.zeros((n,), dtype=np.int32)

    for idx in range(n):
        s = int(seed_arr[idx])
        d = int(delay_arr[idx])
        l = int(layout_arr[idx])
        o = int(order_arr[idx])
        ns = next_seed_map[s]
        p_idx = lookup[(ns, d, l, o)]
        partner_seed[idx] = ns

        for a in (0, 1):
            opp = 1 - a
            pos_a = int(starts[idx]) + 1 + a
            pos_opp = int(starts[idx]) + 1 + opp

            changed = x[idx].copy()
            changed[pos_opp] = x[p_idx, int(starts[p_idx]) + 1 + opp]
            x_changed[idx, a] = changed

            own_prev = x[idx, pos_a]
            opp_orig = x[idx, pos_opp]
            opp_new = changed[pos_opp]
            raw_orig[idx, a] = mixed_world.mix_pair(own_prev, opp_orig)
            raw_changed[idx, a] = mixed_world.mix_pair(own_prev, opp_new)

    return {
        "x_orig": x,
        "x_changed": x_changed,
        "mask": mask,
        "raw_orig": raw_orig,
        "raw_changed": raw_changed,
        "seed": seed_arr,
        "partner_seed": partner_seed,
        "delay": delay_arr,
        "layout": layout_arr,
        "order": order_arr,
    }


def _sq_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sum((a - b) ** 2, axis=-1)


def score_bidirectional_pair(
    pred_orig: np.ndarray,
    pred_changed: np.ndarray,
    tgt_orig: np.ndarray,
    tgt_changed: np.ndarray,
) -> np.ndarray:
    """Strict 2x2 matching in both rows and columns.

    Inputs have shape ``[M, D]``. Returns bool ``[M]``.
    """
    d00 = _sq_dist(pred_orig, tgt_orig)
    d01 = _sq_dist(pred_orig, tgt_changed)
    d10 = _sq_dist(pred_changed, tgt_orig)
    d11 = _sq_dist(pred_changed, tgt_changed)

    finite = np.isfinite(d00) & np.isfinite(d01) & np.isfinite(d10) & np.isfinite(d11)
    rows_ok = (d00 < d01) & (d11 < d10)
    cols_ok = (d00 < d10) & (d11 < d01)
    return finite & rows_ok & cols_ok


def score_cell(
    pred_orig: np.ndarray,
    pred_changed: np.ndarray,
    tgt_orig: np.ndarray,
    tgt_changed: np.ndarray,
    world_seeds: np.ndarray,
) -> dict[str, Any]:
    """Score one (delay, layout) cell across both actions and all orders.

    Inputs have shape ``[M, 2, D]`` where axis 1 is action (0, 1).
    """
    def _both_actions_ok(p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
        ok0 = score_bidirectional_pair(p0[:, 0, :], p1[:, 0, :], tgt_orig[:, 0, :], tgt_changed[:, 0, :])
        ok1 = score_bidirectional_pair(p0[:, 1, :], p1[:, 1, :], tgt_orig[:, 1, :], tgt_changed[:, 1, :])
        return ok0 & ok1

    model_rows = _both_actions_ok(pred_orig, pred_changed)
    repeated_rows = _both_actions_ok(pred_orig, pred_orig)
    reversed_rows = _both_actions_ok(pred_changed, pred_orig)
    exact_rows = _both_actions_ok(tgt_orig, tgt_changed)

    model_g, total_g = predictive_eval.count_strict_groups(model_rows, world_seeds)
    repeated_g, _ = predictive_eval.count_strict_groups(repeated_rows, world_seeds)
    reversed_g, _ = predictive_eval.count_strict_groups(reversed_rows, world_seeds)
    exact_g, _ = predictive_eval.count_strict_groups(exact_rows, world_seeds)

    return {
        "total_groups": total_g,
        "model_groups": model_g,
        "repeated_groups": repeated_g,
        "reversed_groups": reversed_g,
        "exact_groups": exact_g,
        "margin_over_repeated": model_g - repeated_g,
    }


def evaluate_gate_for_seed(
    seed_cells: dict[str, dict[str, Any]],
    *,
    delays: tuple[int, ...] = TEST_DELAYS,
    layouts: tuple[int, ...] = TEST_LAYOUTS,
    thresholds: dict[int, int] | None = None,
    margin: int = GATE_MARGIN_OVER_REPEATED,
) -> tuple[bool, list[str]]:
    """Check J608 partner-sensitivity decision gate for one JEPA seed."""
    thr = GATE_THRESHOLDS if thresholds is None else thresholds
    failures: list[str] = []
    for delay in delays:
        req = thr[delay]
        for layout in layouts:
            key = f"d{delay}_l{layout}"
            if key not in seed_cells:
                failures.append(f"{key}: missing cell")
                continue
            m = seed_cells[key]
            if m["total_groups"] != 32 or m["exact_groups"] != 32:
                failures.append(f"{key}: incomplete exact control")
            if m["model_groups"] < req:
                failures.append(f"{key}: model_groups {m['model_groups']} < {req}")
            if m["model_groups"] - m["repeated_groups"] < margin:
                failures.append(
                    f"{key}: margin over repeated "
                    f"{m['model_groups'] - m['repeated_groups']} < {margin}"
                )
    return len(failures) == 0, failures


def run_policy(
    params: dict[str, np.ndarray],
    target: dict[str, np.ndarray],
    cases: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Run checkpoint in JAX FP32 highest precision on original and swapped histories."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_default_matmul_precision", "highest")
    predictive = _load_predictive_model()

    j_params = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in params.items()}
    j_target = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in target.items()}

    x_orig = jnp.asarray(cases["x_orig"], dtype=jnp.float32)
    x_changed = jnp.asarray(cases["x_changed"], dtype=jnp.float32)
    mask = jnp.asarray(cases["mask"], dtype=bool)
    raw_orig = jnp.asarray(cases["raw_orig"], dtype=jnp.float32)
    raw_changed = jnp.asarray(cases["raw_changed"], dtype=jnp.float32)

    n = x_orig.shape[0]
    a0 = jnp.zeros((n,), dtype=jnp.int32)
    a1 = jnp.ones((n,), dtype=jnp.int32)

    h_orig = predictive.context(j_params, x_orig, mask)
    pred_orig = jnp.stack(
        [predictive.predict(j_params, h_orig, a0), predictive.predict(j_params, h_orig, a1)],
        axis=1,
    )

    h_ch0 = predictive.context(j_params, x_changed[:, 0], mask)
    h_ch1 = predictive.context(j_params, x_changed[:, 1], mask)
    pred_changed = jnp.stack(
        [predictive.predict(j_params, h_ch0, a0), predictive.predict(j_params, h_ch1, a1)],
        axis=1,
    )

    tgt_orig = predictive.encode(j_target, raw_orig)
    tgt_changed = predictive.encode(j_target, raw_changed)

    return {
        "pred_orig": np.asarray(pred_orig, dtype=np.float32),
        "pred_changed": np.asarray(pred_changed, dtype=np.float32),
        "tgt_orig": np.asarray(tgt_orig, dtype=np.float32),
        "tgt_changed": np.asarray(tgt_changed, dtype=np.float32),
    }


def evaluate_fit(
    fit_dir: Path,
    out_dir: Path,
    *,
    model_seeds: tuple[int, ...] = MODEL_SEEDS,
    test_seeds: tuple[int, ...] = TEST_SEEDS,
    delays: tuple[int, ...] = TEST_DELAYS,
    layouts: tuple[int, ...] = TEST_LAYOUTS,
) -> dict[str, Any]:
    """Evaluate JEPA checkpoints under ``fit_dir`` and write ``scores.json`` and ``audit.npz``."""
    dataset = mixed_world.build(list(test_seeds), list(delays), list(layouts))
    from itertools import product

    expected = set(product(test_seeds, delays, layouts, (0, 1)))
    observed = list(zip(*(dataset[k] for k in ("seed", "delay", "layout", "order")), strict=True))
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError("Expected both orders exactly once for every test cell")
    cases = build_partner_swap_cases(dataset)

    delay_arr = cases["delay"]
    layout_arr = cases["layout"]
    seed_arr = cases["seed"]

    audit: dict[str, np.ndarray] = {
        "x_orig": cases["x_orig"],
        "x_changed": cases["x_changed"],
        "mask": cases["mask"],
        "raw_orig": cases["raw_orig"],
        "raw_changed": cases["raw_changed"],
        "seed": seed_arr,
        "partner_seed": cases["partner_seed"],
        "delay": delay_arr,
        "layout": layout_arr,
        "order": cases["order"],
    }

    results: dict[str, Any] = {
        "config": {
            "fit_dir": str(fit_dir),
            "out_dir": str(out_dir),
            "arm": ARM,
            "model_seeds": list(model_seeds),
            "test_seeds": [int(test_seeds[0]), int(test_seeds[-1])],
            "delays": list(delays),
            "layouts": list(layouts),
            "precision": "float32_highest",
        },
        "seeds": {},
        "gate": {},
    }

    all_finite = True
    gate_passed = True
    for mseed in model_seeds:
        ckpt_path = fit_dir / ARM / f"{mseed}.npz"
        params, target = predictive_eval.load_checkpoint(ckpt_path)
        outputs = run_policy(params, target, cases)

        prefix = f"{ARM}_s{mseed}__"
        for k, v in outputs.items():
            audit[prefix + k] = v
            if not np.all(np.isfinite(v)):
                all_finite = False

        cells: dict[str, dict[str, Any]] = {}
        for delay in delays:
            for layout in layouts:
                idx = (delay_arr == delay) & (layout_arr == layout)
                key = f"d{delay}_l{layout}"
                cells[key] = score_cell(
                    outputs["pred_orig"][idx],
                    outputs["pred_changed"][idx],
                    outputs["tgt_orig"][idx],
                    outputs["tgt_changed"][idx],
                    seed_arr[idx],
                )
        results["seeds"][str(mseed)] = cells

        ok, reasons = evaluate_gate_for_seed(cells, delays=delays, layouts=layouts)
        results["gate"][str(mseed)] = {"passed": ok, "failures": reasons}
        gate_passed = gate_passed and ok

    results["all_finite"] = all_finite
    results["gate_passed"] = gate_passed and all_finite

    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "scores.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    np.savez(out_dir / "audit.npz", **audit)
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Independent J608 partner-swap test.")
    parser.add_argument("--fit", type=Path, required=True, help="Directory with jepa/{seed}.npz")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    evaluate_fit(args.fit, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
