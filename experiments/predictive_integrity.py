"""Standalone integrity validator for J600/J601 predictive runs (J605).

Usage:
    python -m experiments.predictive_integrity --root PATH

Validates ``fit/metrics.json``, ``eval/scores.json``, and ``eval/audit.npz``
against the exact default protocol without editing historical evaluators or
adding new acceptance criteria. Allows valid negative results; rejects
incomplete, non-finite, malformed, or inconsistent artifacts. Avoids pickle.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from experiments import predictive_eval

ARMS: tuple[str, ...] = ("jepa", "supervised")
MODEL_SEEDS: tuple[int, ...] = (11, 12, 13)
TEST_SEEDS: tuple[int, ...] = tuple(range(599000, 599032))
TEST_DELAYS: tuple[int, ...] = (1, 3)
TEST_LAYOUTS: tuple[int, ...] = (0, 1)
ORDERS: tuple[int, ...] = (0, 1)
EXPECTED_CELLS: tuple[str, ...] = tuple(
    f"d{d}_l{l}" for d in TEST_DELAYS for l in TEST_LAYOUTS
)

# Default fit budget from experiments/predictive_fit.py
DEFAULT_WIDTH: int = 112
DEFAULT_STEPS: int = 1500
DEFAULT_BATCH_SIZE: int = 128
DEFAULT_LR: float = 0.001
DEFAULT_EMA_DECAY: float = 0.99
DEFAULT_REPORT_STEPS: tuple[int, ...] = (0, 100, 500, 1500)
DEFAULT_TRAIN_SEED_START: int = 598000
DEFAULT_TRAIN_SEED_END: int = 598511
DEFAULT_TRAIN_DELAYS: tuple[int, ...] = (1, 2)
DEFAULT_TRAIN_LAYOUTS: tuple[int, ...] = (0,)
FIXED_SUBSET_SIZE: int = 256
EXPECTED_N_TRAIN: int = (
    (DEFAULT_TRAIN_SEED_END - DEFAULT_TRAIN_SEED_START + 1)
    * len(DEFAULT_TRAIN_DELAYS)
    * len(DEFAULT_TRAIN_LAYOUTS)
    * len(ORDERS)
)

# J601 decision gate thresholds from experiments/predictive_eval.py
GATE_THRESHOLDS: dict[int, int] = {1: 29, 3: 26}
GATE_MARGIN_OVER_CONTROL: int = 15
GATE_MIN_EFF_RANK: float = 8.0
GATE_MIN_MEAN_STD: float = 0.1

# Exact default protocol shapes and parameter counts (width=112, J598/J603).
EXPECTED_VEC_DIM: int = 32
EXPECTED_MAX_SEQ_LEN: int = 6
EXPECTED_PARAM_COUNT: int = 68530
EXPECTED_TARGET_PARAM_COUNT: int = 4256
RECONCILE_RTOL: float = 1e-8
RECONCILE_ATOL: float = 1e-10

INT_COUNT_FIELDS: tuple[str, ...] = (
    "total_groups",
    "match_groups",
    "choice_groups",
    "mean_match_groups",
    "mean_choice_groups",
    "rev_match_groups",
    "rev_choice_groups",
    "supervised_groups",
)
FLOAT_METRIC_FIELDS: tuple[str, ...] = (
    "supervised_item_acc",
    "target_eff_rank",
    "pred_eff_rank",
    "target_mean_std",
    "pred_mean_std",
)
DATASET_ARRAY_KEYS: tuple[str, ...] = (
    "x",
    "mask",
    "future",
    "goals",
    "labels",
    "seed",
    "delay",
    "layout",
    "order",
)
OUTPUT_ARRAY_SUFFIXES: tuple[str, ...] = (
    "preds",
    "target_future",
    "target_goals",
    "sup_logits",
)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return False


def _load_json_strict(path: Path, errors: list[str], label: str) -> Any | None:
    if not path.is_file():
        errors.append(f"{label}: missing file {path}")
        return None

    def _reject_constant(token: str) -> None:
        raise ValueError(f"Non-finite JSON constant: {token}")

    try:
        text = path.read_text(encoding="utf-8")
        return json.loads(text, parse_constant=_reject_constant)
    except Exception as exc:
        errors.append(f"{label}: failed to parse strict JSON: {exc}")
        return None


def _check_fit_metrics(metrics: Any, errors: list[str]) -> None:
    if not isinstance(metrics, dict):
        errors.append("fit/metrics.json: root must be a JSON object")
        return

    for key in ("config", "n_train", "batch_hashes", "runs"):
        if key not in metrics:
            errors.append(f"fit/metrics.json: missing top-level field '{key}'")

    cfg = metrics.get("config")
    if not isinstance(cfg, dict):
        errors.append("fit/metrics.json: 'config' must be an object")
    else:
        expected_cfg = {
            "width": DEFAULT_WIDTH,
            "seeds": list(MODEL_SEEDS),
            "arms": list(ARMS),
            "steps": DEFAULT_STEPS,
            "batch_size": DEFAULT_BATCH_SIZE,
            "lr": DEFAULT_LR,
            "ema_decay": DEFAULT_EMA_DECAY,
            "precision": "highest",
            "report_steps": list(DEFAULT_REPORT_STEPS),
            "train_seed_start": DEFAULT_TRAIN_SEED_START,
            "train_seed_end": DEFAULT_TRAIN_SEED_END,
            "train_delays": list(DEFAULT_TRAIN_DELAYS),
            "train_layouts": list(DEFAULT_TRAIN_LAYOUTS),
            "fixed_subset_size": FIXED_SUBSET_SIZE,
        }
        for key, expected in expected_cfg.items():
            if key not in cfg:
                errors.append(f"fit/metrics.json: config missing '{key}'")
            elif isinstance(expected, float):
                if not _is_finite_number(cfg[key]) or not math.isclose(
                    float(cfg[key]), expected, rel_tol=1e-9, abs_tol=1e-12
                ):
                    errors.append(
                        f"fit/metrics.json: config.{key}={cfg[key]!r} != {expected!r}"
                    )
            elif cfg[key] != expected:
                errors.append(
                    f"fit/metrics.json: config.{key}={cfg[key]!r} != {expected!r}"
                )

    n_train = metrics.get("n_train")
    if not _is_int(n_train) or n_train != EXPECTED_N_TRAIN:
        errors.append(
            f"fit/metrics.json: n_train={n_train!r} != {EXPECTED_N_TRAIN}"
        )

    expected_seed_keys = {str(s) for s in MODEL_SEEDS}
    batch_hashes = metrics.get("batch_hashes")
    if not isinstance(batch_hashes, dict):
        errors.append("fit/metrics.json: 'batch_hashes' must be an object")
        batch_hashes = {}
    elif set(batch_hashes.keys()) != expected_seed_keys:
        errors.append(
            f"fit/metrics.json: batch_hashes keys {sorted(batch_hashes.keys())} != {sorted(expected_seed_keys)}"
        )
    else:
        for sk, val in batch_hashes.items():
            if not isinstance(val, str) or not val.strip():
                errors.append(f"fit/metrics.json: batch_hashes[{sk}] must be a non-empty string")

    runs = metrics.get("runs")
    if not isinstance(runs, dict):
        errors.append("fit/metrics.json: 'runs' must be an object")
        return

    if set(runs.keys()) != set(ARMS):
        errors.append(
            f"fit/metrics.json: runs arms {sorted(runs.keys())} != {sorted(ARMS)}"
        )

    required_run_fields = (
        "seed",
        "width",
        "losses",
        "finite",
        "batch_hash",
        "param_count",
        "target_param_count",
        "n_train",
        "checkpoint",
    )
    expected_step_keys = {str(s) for s in DEFAULT_REPORT_STEPS}
    for arm in ARMS:
        arm_runs = runs.get(arm)
        if not isinstance(arm_runs, dict):
            errors.append(f"fit/metrics.json: runs[{arm}] missing or not an object")
            continue
        if set(arm_runs.keys()) != expected_seed_keys:
            errors.append(
                f"fit/metrics.json: runs[{arm}] seeds {sorted(arm_runs.keys())} != {sorted(expected_seed_keys)}"
            )
        for mseed in MODEL_SEEDS:
            sk = str(mseed)
            entry = arm_runs.get(sk)
            if not isinstance(entry, dict):
                errors.append(f"fit/metrics.json: runs[{arm}][{sk}] missing or not an object")
                continue
            for field in required_run_fields:
                if field not in entry:
                    errors.append(f"fit/metrics.json: runs[{arm}][{sk}] missing '{field}'")
            if entry.get("seed") != mseed or not _is_int(entry.get("seed")):
                errors.append(f"fit/metrics.json: runs[{arm}][{sk}].seed={entry.get('seed')!r} != {mseed}")
            if entry.get("width") != DEFAULT_WIDTH or not _is_int(entry.get("width")):
                errors.append(
                    f"fit/metrics.json: runs[{arm}][{sk}].width={entry.get('width')!r} != {DEFAULT_WIDTH}"
                )
            if entry.get("finite") is not True:
                errors.append(f"fit/metrics.json: runs[{arm}][{sk}].finite must be True")
            if entry.get("n_train") != EXPECTED_N_TRAIN or not _is_int(entry.get("n_train")):
                errors.append(
                    f"fit/metrics.json: runs[{arm}][{sk}].n_train={entry.get('n_train')!r} != {EXPECTED_N_TRAIN}"
                )
            expected_hash = batch_hashes.get(sk) if isinstance(batch_hashes, dict) else None
            if expected_hash is not None and entry.get("batch_hash") != expected_hash:
                errors.append(
                    f"fit/metrics.json: runs[{arm}][{sk}].batch_hash does not match batch_hashes[{sk}]"
                )
            for pfield, expected_p in (
                ("param_count", EXPECTED_PARAM_COUNT),
                ("target_param_count", EXPECTED_TARGET_PARAM_COUNT),
            ):
                pval = entry.get(pfield)
                if not _is_int(pval) or pval != expected_p:
                    errors.append(
                        f"fit/metrics.json: runs[{arm}][{sk}].{pfield}={pval!r} != {expected_p}"
                    )
            ckpt = entry.get("checkpoint")
            if not isinstance(ckpt, str) or not ckpt.strip():
                errors.append(
                    f"fit/metrics.json: runs[{arm}][{sk}].checkpoint must be non-empty string"
                )
            losses = entry.get("losses")
            if not isinstance(losses, dict):
                errors.append(f"fit/metrics.json: runs[{arm}][{sk}].losses must be an object")
            elif set(losses.keys()) != expected_step_keys:
                errors.append(
                    f"fit/metrics.json: runs[{arm}][{sk}].losses keys "
                    f"{sorted(losses.keys())} != {sorted(expected_step_keys)}"
                )
            else:
                for step_k, loss_v in losses.items():
                    if not _is_finite_number(loss_v):
                        errors.append(
                            f"fit/metrics.json: runs[{arm}][{sk}].losses[{step_k}]={loss_v!r} is not finite"
                        )


def _expected_gate_for_seed(seed_cells: dict[str, Any]) -> tuple[bool, list[str]]:
    failures: list[str] = []
    for delay in TEST_DELAYS:
        req = GATE_THRESHOLDS[delay]
        for layout in TEST_LAYOUTS:
            cell_key = f"d{delay}_l{layout}"
            m = seed_cells.get(cell_key)
            if not isinstance(m, dict):
                failures.append(f"{cell_key}: missing cell")
                continue
            if m["match_groups"] < req:
                failures.append(f"{cell_key}: match_groups < {req}")
            if m["choice_groups"] < req:
                failures.append(f"{cell_key}: choice_groups < {req}")
            if m["match_groups"] - m["mean_match_groups"] < GATE_MARGIN_OVER_CONTROL:
                failures.append(f"{cell_key}: match margin over mean < {GATE_MARGIN_OVER_CONTROL}")
            if m["choice_groups"] - m["mean_choice_groups"] < GATE_MARGIN_OVER_CONTROL:
                failures.append(f"{cell_key}: choice margin over mean < {GATE_MARGIN_OVER_CONTROL}")
            if m["match_groups"] - m["rev_match_groups"] < GATE_MARGIN_OVER_CONTROL:
                failures.append(f"{cell_key}: match margin over rev < {GATE_MARGIN_OVER_CONTROL}")
            if m["choice_groups"] - m["rev_choice_groups"] < GATE_MARGIN_OVER_CONTROL:
                failures.append(f"{cell_key}: choice margin over rev < {GATE_MARGIN_OVER_CONTROL}")
            if float(m["target_eff_rank"]) < GATE_MIN_EFF_RANK:
                failures.append(f"{cell_key}: target_eff_rank < {GATE_MIN_EFF_RANK}")
            if float(m["pred_eff_rank"]) < GATE_MIN_EFF_RANK:
                failures.append(f"{cell_key}: pred_eff_rank < {GATE_MIN_EFF_RANK}")
            if float(m["target_mean_std"]) < GATE_MIN_MEAN_STD:
                failures.append(f"{cell_key}: target_mean_std < {GATE_MIN_MEAN_STD}")
            if float(m["pred_mean_std"]) < GATE_MIN_MEAN_STD:
                failures.append(f"{cell_key}: pred_mean_std < {GATE_MIN_MEAN_STD}")
    return len(failures) == 0, failures


def _check_eval_scores(scores: Any, errors: list[str]) -> None:
    if not isinstance(scores, dict):
        errors.append("eval/scores.json: root must be a JSON object")
        return

    for key in ("config", "arms", "gate", "gate_passed"):
        if key not in scores:
            errors.append(f"eval/scores.json: missing top-level field '{key}'")

    cfg = scores.get("config")
    if not isinstance(cfg, dict):
        errors.append("eval/scores.json: 'config' must be an object")
    else:
        expected_cfg = {
            "arms": list(ARMS),
            "model_seeds": list(MODEL_SEEDS),
            "test_seeds": [TEST_SEEDS[0], TEST_SEEDS[-1]],
            "delays": list(TEST_DELAYS),
            "layouts": list(TEST_LAYOUTS),
            "precision": "float32_highest",
        }
        for key, expected in expected_cfg.items():
            if key not in cfg:
                errors.append(f"eval/scores.json: config missing '{key}'")
            elif cfg[key] != expected:
                errors.append(
                    f"eval/scores.json: config.{key}={cfg[key]!r} != {expected!r}"
                )

    arms = scores.get("arms")
    expected_seed_keys = {str(s) for s in MODEL_SEEDS}
    expected_cells = set(EXPECTED_CELLS)
    valid_jepa_cells: dict[str, dict[str, Any]] = {}

    if not isinstance(arms, dict):
        errors.append("eval/scores.json: 'arms' must be an object")
    else:
        if set(arms.keys()) != set(ARMS):
            errors.append(
                f"eval/scores.json: arms keys {sorted(arms.keys())} != {sorted(ARMS)}"
            )
        for arm in ARMS:
            arm_data = arms.get(arm)
            if not isinstance(arm_data, dict):
                errors.append(f"eval/scores.json: arms[{arm}] missing or not an object")
                continue
            if set(arm_data.keys()) != expected_seed_keys:
                errors.append(
                    f"eval/scores.json: arms[{arm}] seeds {sorted(arm_data.keys())} != {sorted(expected_seed_keys)}"
                )
            for mseed in MODEL_SEEDS:
                sk = str(mseed)
                cells = arm_data.get(sk)
                if not isinstance(cells, dict):
                    errors.append(f"eval/scores.json: arms[{arm}][{sk}] missing or not an object")
                    continue
                if set(cells.keys()) != expected_cells:
                    errors.append(
                        f"eval/scores.json: arms[{arm}][{sk}] cells "
                        f"{sorted(cells.keys())} != {sorted(expected_cells)}"
                    )
                seed_ok = True
                for cell_key in EXPECTED_CELLS:
                    cell = cells.get(cell_key)
                    if not isinstance(cell, dict):
                        errors.append(f"eval/scores.json: arms[{arm}][{sk}][{cell_key}] missing or not an object")
                        seed_ok = False
                        continue
                    for f in INT_COUNT_FIELDS:
                        if f not in cell or not _is_int(cell[f]):
                            errors.append(
                                f"eval/scores.json: arms[{arm}][{sk}][{cell_key}].{f} must be int"
                            )
                            seed_ok = False
                    if seed_ok and cell["total_groups"] != len(TEST_SEEDS):
                        errors.append(
                            f"eval/scores.json: arms[{arm}][{sk}][{cell_key}].total_groups="
                            f"{cell['total_groups']} != {len(TEST_SEEDS)}"
                        )
                        seed_ok = False
                    for f in INT_COUNT_FIELDS:
                        if f == "total_groups":
                            continue
                        val = cell.get(f)
                        if _is_int(val) and not (0 <= val <= len(TEST_SEEDS)):
                            errors.append(
                                f"eval/scores.json: arms[{arm}][{sk}][{cell_key}].{f}={val} out of [0, {len(TEST_SEEDS)}]"
                            )
                            seed_ok = False
                    for f in FLOAT_METRIC_FIELDS:
                        if f not in cell or not _is_finite_number(cell[f]):
                            errors.append(
                                f"eval/scores.json: arms[{arm}][{sk}][{cell_key}].{f} must be finite number"
                            )
                            seed_ok = False
                        else:
                            val = float(cell[f])
                            if f == "supervised_item_acc" and not (0.0 <= val <= 1.0):
                                errors.append(
                                    f"eval/scores.json: arms[{arm}][{sk}][{cell_key}].{f}={val} out of [0, 1]"
                                )
                            elif val < 0.0:
                                errors.append(
                                    f"eval/scores.json: arms[{arm}][{sk}][{cell_key}].{f}={val} < 0"
                                )
                if arm == "jepa" and seed_ok and set(cells.keys()) == expected_cells:
                    valid_jepa_cells[sk] = cells

    gate = scores.get("gate")
    gate_passed = scores.get("gate_passed")
    if not isinstance(gate_passed, bool):
        errors.append("eval/scores.json: 'gate_passed' must be bool")

    if not isinstance(gate, dict):
        errors.append("eval/scores.json: 'gate' must be an object")
        return

    if set(gate.keys()) != expected_seed_keys:
        errors.append(
            f"eval/scores.json: gate keys {sorted(gate.keys())} != {sorted(expected_seed_keys)}"
        )

    computed_all_passed = True
    have_all_computed = True
    for mseed in MODEL_SEEDS:
        sk = str(mseed)
        g = gate.get(sk)
        if not isinstance(g, dict):
            errors.append(f"eval/scores.json: gate[{sk}] missing or not an object")
            have_all_computed = False
            continue
        passed = g.get("passed")
        failures = g.get("failures")
        if not isinstance(passed, bool):
            errors.append(f"eval/scores.json: gate[{sk}].passed must be bool")
            have_all_computed = False
            continue
        if not isinstance(failures, list) or not all(isinstance(x, str) for x in failures):
            errors.append(f"eval/scores.json: gate[{sk}].failures must be list of strings")
        elif passed and len(failures) != 0:
            errors.append(f"eval/scores.json: gate[{sk}] passed=True but failures is non-empty")
        elif not passed and len(failures) == 0:
            errors.append(f"eval/scores.json: gate[{sk}] passed=False but failures is empty")

        if sk in valid_jepa_cells:
            expected_ok, _ = _expected_gate_for_seed(valid_jepa_cells[sk])
            if passed != expected_ok:
                errors.append(
                    f"eval/scores.json: gate[{sk}].passed={passed} disagrees with recomputed gate={expected_ok}"
                )
            computed_all_passed = computed_all_passed and expected_ok
        else:
            have_all_computed = False

    if have_all_computed and isinstance(gate_passed, bool):
        if gate_passed != computed_all_passed:
            errors.append(
                f"eval/scores.json: gate_passed={gate_passed} disagrees with recomputed {computed_all_passed}"
            )


def _check_array_spec(
    arrays: dict[str, np.ndarray],
    key: str,
    expected_shape: tuple[int, ...],
    expected_dtype: np.dtype[Any],
    errors: list[str],
) -> bool:
    if key not in arrays:
        return False
    arr = arrays[key]
    ok = True
    if arr.shape != expected_shape:
        errors.append(f"eval/audit.npz: '{key}' shape {arr.shape} != {expected_shape}")
        ok = False
    if arr.dtype != expected_dtype:
        errors.append(f"eval/audit.npz: '{key}' dtype {arr.dtype} != {expected_dtype}")
        ok = False
    return ok


def _check_audit_npz(path: Path, scores: Any, errors: list[str]) -> None:
    if not path.is_file():
        errors.append(f"eval/audit.npz: missing file {path}")
        return

    try:
        with np.load(path, allow_pickle=False) as data:
            keys = set(data.files)
            required = set(DATASET_ARRAY_KEYS)
            for arm in ARMS:
                for mseed in MODEL_SEEDS:
                    prefix = f"{arm}_s{mseed}__"
                    for suffix in OUTPUT_ARRAY_SUFFIXES:
                        required.add(prefix + suffix)

            missing = sorted(required - keys)
            if missing:
                errors.append(f"eval/audit.npz: missing arrays {missing}")

            arrays: dict[str, np.ndarray] = {}
            for key in data.files:
                arr = np.asarray(data[key])
                if arr.dtype == object:
                    errors.append(f"eval/audit.npz: array '{key}' has disallowed object dtype")
                    continue
                if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.complexfloating):
                    if not bool(np.all(np.isfinite(arr))):
                        errors.append(f"eval/audit.npz: array '{key}' contains non-finite values")
                arrays[key] = arr
    except Exception as exc:
        errors.append(f"eval/audit.npz: failed to load without pickle: {exc}")
        return

    expected_n = len(TEST_SEEDS) * len(TEST_DELAYS) * len(TEST_LAYOUTS) * len(ORDERS)
    f32 = np.dtype(np.float32)
    i32 = np.dtype(np.int32)
    b8 = np.dtype(np.bool_)

    meta_ok = True
    for k in ("seed", "delay", "layout", "order"):
        meta_ok = _check_array_spec(arrays, k, (expected_n,), i32, errors) and meta_ok

    x_ok = _check_array_spec(arrays, "x", (expected_n, EXPECTED_MAX_SEQ_LEN, EXPECTED_VEC_DIM), f32, errors)
    mask_ok = _check_array_spec(arrays, "mask", (expected_n, EXPECTED_MAX_SEQ_LEN), b8, errors)
    future_ok = _check_array_spec(arrays, "future", (expected_n, 2, EXPECTED_VEC_DIM), f32, errors)
    goals_ok = _check_array_spec(arrays, "goals", (expected_n, 2, EXPECTED_VEC_DIM), f32, errors)
    labels_ok = _check_array_spec(arrays, "labels", (expected_n, 2), i32, errors)

    if not meta_ok:
        return

    seed_arr = arrays["seed"]
    delay_arr = arrays["delay"]
    layout_arr = arrays["layout"]
    order_arr = arrays["order"]

    coverage_ok = True
    if set(int(x) for x in np.unique(seed_arr)) != set(TEST_SEEDS):
        errors.append(
            f"eval/audit.npz: test seeds do not match exact range {TEST_SEEDS[0]}..{TEST_SEEDS[-1]}"
        )
        coverage_ok = False
    if set(int(x) for x in np.unique(delay_arr)) != set(TEST_DELAYS):
        errors.append(f"eval/audit.npz: delays do not match exact {TEST_DELAYS}")
        coverage_ok = False
    if set(int(x) for x in np.unique(layout_arr)) != set(TEST_LAYOUTS):
        errors.append(f"eval/audit.npz: layouts do not match exact {TEST_LAYOUTS}")
        coverage_ok = False

    # Every (seed, delay, layout) must have exactly two rows: orders {0, 1}.
    for s in TEST_SEEDS:
        s_mask = seed_arr == s
        for d in TEST_DELAYS:
            sd_mask = s_mask & (delay_arr == d)
            for l in TEST_LAYOUTS:
                idx = sd_mask & (layout_arr == l)
                count = int(np.sum(idx))
                if count != 2:
                    errors.append(
                        f"eval/audit.npz: world={s} delay={d} layout={l} has {count} rows, expected 2"
                    )
                    coverage_ok = False
                elif set(int(x) for x in order_arr[idx]) != set(ORDERS):
                    errors.append(
                        f"eval/audit.npz: world={s} delay={d} layout={l} orders != {list(ORDERS)}"
                    )
                    coverage_ok = False

    if labels_ok and not np.all(np.isin(arrays["labels"], [0, 1])):
        errors.append("eval/audit.npz: labels must be in {0, 1}")
        labels_ok = False

    if mask_ok and coverage_ok:
        mask = arrays["mask"]
        x = arrays["x"] if x_ok else None
        for i in range(expected_n):
            valid_len = int(delay_arr[i]) + 3
            if not bool(np.all(mask[i, :valid_len])) or bool(np.any(mask[i, valid_len:])):
                errors.append(
                    f"eval/audit.npz: row {i} mask does not match delay={int(delay_arr[i])} right-padding"
                )
                break
            if x is not None and not bool(np.all(x[i, valid_len:, :] == 0.0)):
                errors.append(
                    f"eval/audit.npz: row {i} padded x entries are non-zero"
                )
                break

    if labels_ok and future_ok and goals_ok:
        labels = arrays["labels"]
        future = arrays["future"]
        goals = arrays["goals"]
        row_idx = np.arange(expected_n)[:, None]
        expected_goals = future[row_idx, labels]
        if not np.array_equal(goals, expected_goals):
            errors.append("eval/audit.npz: goals do not match future[labels]")

    arms_scores = scores.get("arms") if isinstance(scores, dict) else None
    for arm in ARMS:
        for mseed in MODEL_SEEDS:
            prefix = f"{arm}_s{mseed}__"
            p_ok = _check_array_spec(arrays, prefix + "preds", (expected_n, 2, EXPECTED_VEC_DIM), f32, errors)
            tf_ok = _check_array_spec(arrays, prefix + "target_future", (expected_n, 2, EXPECTED_VEC_DIM), f32, errors)
            tg_ok = _check_array_spec(arrays, prefix + "target_goals", (expected_n, 2, EXPECTED_VEC_DIM), f32, errors)
            sl_ok = _check_array_spec(arrays, prefix + "sup_logits", (expected_n, 2, 2), f32, errors)

            if not (coverage_ok and labels_ok and p_ok and tf_ok and tg_ok and sl_ok):
                continue
            if not isinstance(arms_scores, dict):
                continue
            arm_data = arms_scores.get(arm)
            seed_cells = arm_data.get(str(mseed)) if isinstance(arm_data, dict) else None
            if not isinstance(seed_cells, dict):
                continue

            preds = arrays[prefix + "preds"]
            tf = arrays[prefix + "target_future"]
            tg = arrays[prefix + "target_goals"]
            if not np.array_equal(tg, tf[np.arange(expected_n)[:, None], arrays["labels"]]):
                errors.append(f"{prefix}encoded goals disagree with labeled targets")
            sl = arrays[prefix + "sup_logits"]
            labels = arrays["labels"]
            for delay in TEST_DELAYS:
                for layout in TEST_LAYOUTS:
                    cell_key = f"d{delay}_l{layout}"
                    saved = seed_cells.get(cell_key)
                    if not isinstance(saved, dict):
                        continue
                    idx = (delay_arr == delay) & (layout_arr == layout)
                    recomputed = predictive_eval.score_cell(
                        preds[idx],
                        tf[idx],
                        tg[idx],
                        sl[idx],
                        labels[idx],
                        seed_arr[idx],
                    )
                    for field in INT_COUNT_FIELDS:
                        if field in saved and saved[field] != recomputed[field]:
                            errors.append(
                                f"eval/audit.npz: {arm} s{mseed} {cell_key}.{field} "
                                f"saved={saved[field]!r} != recomputed={recomputed[field]!r}"
                            )
                    for field in FLOAT_METRIC_FIELDS:
                        if field in saved and _is_finite_number(saved[field]):
                            if not math.isclose(
                                float(saved[field]),
                                float(recomputed[field]),
                                rel_tol=RECONCILE_RTOL,
                                abs_tol=RECONCILE_ATOL,
                            ):
                                errors.append(
                                    f"eval/audit.npz: {arm} s{mseed} {cell_key}.{field} "
                                    f"saved={saved[field]!r} != recomputed={recomputed[field]!r}"
                                )


def validate_run(root: str | Path) -> tuple[bool, list[str]]:
    """Validate a complete run directory under ``root``."""
    root_path = Path(root)
    errors: list[str] = []

    if not root_path.is_dir():
        return False, [f"root directory does not exist: {root_path}"]

    metrics = _load_json_strict(root_path / "fit" / "metrics.json", errors, "fit/metrics.json")
    if metrics is not None:
        _check_fit_metrics(metrics, errors)

    scores = _load_json_strict(root_path / "eval" / "scores.json", errors, "eval/scores.json")
    if scores is not None:
        _check_eval_scores(scores, errors)

    _check_audit_npz(root_path / "eval" / "audit.npz", scores, errors)
    return len(errors) == 0, errors


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate JEPA predictive run integrity (J605)."
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Run root containing fit/metrics.json, eval/scores.json, eval/audit.npz",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ok, errors = validate_run(args.root)
    if ok:
        print(f"OK: {args.root}")
        return 0
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
