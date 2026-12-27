"""Tests for experiments/predictive_integrity.py using synthetic DEV fixtures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments import predictive_eval
from experiments import predictive_integrity as pi


def _make_valid_root(tmp_path: Path, *, passing: bool = True) -> Path:
    root = tmp_path / "run"
    (root / "fit").mkdir(parents=True)
    (root / "eval").mkdir(parents=True)

    batch_hashes = {str(s): f"{s:064x}" for s in pi.MODEL_SEEDS}
    runs: dict[str, dict[str, Any]] = {}
    for arm in pi.ARMS:
        runs[arm] = {}
        for s in pi.MODEL_SEEDS:
            sk = str(s)
            runs[arm][sk] = {
                "seed": s,
                "width": pi.DEFAULT_WIDTH,
                "losses": {"0": 1.5, "100": 0.8, "500": 0.4, "1500": 0.2},
                "finite": True,
                "batch_hash": batch_hashes[sk],
                "param_count": pi.EXPECTED_PARAM_COUNT,
                "target_param_count": pi.EXPECTED_TARGET_PARAM_COUNT,
                "n_train": pi.EXPECTED_N_TRAIN,
                "checkpoint": f"fit/{arm}/{s}.npz",
            }
    metrics = {
        "config": {
            "width": pi.DEFAULT_WIDTH,
            "seeds": list(pi.MODEL_SEEDS),
            "arms": list(pi.ARMS),
            "steps": pi.DEFAULT_STEPS,
            "batch_size": pi.DEFAULT_BATCH_SIZE,
            "lr": pi.DEFAULT_LR,
            "ema_decay": pi.DEFAULT_EMA_DECAY,
            "precision": "highest",
            "report_steps": list(pi.DEFAULT_REPORT_STEPS),
            "train_seed_start": pi.DEFAULT_TRAIN_SEED_START,
            "train_seed_end": pi.DEFAULT_TRAIN_SEED_END,
            "train_delays": list(pi.DEFAULT_TRAIN_DELAYS),
            "train_layouts": list(pi.DEFAULT_TRAIN_LAYOUTS),
            "fixed_subset_size": pi.FIXED_SUBSET_SIZE,
        },
        "n_train": pi.EXPECTED_N_TRAIN,
        "batch_hashes": batch_hashes,
        "runs": runs,
    }
    (root / "fit" / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    seeds_list: list[int] = []
    delays_list: list[int] = []
    layouts_list: list[int] = []
    orders_list: list[int] = []
    for s in pi.TEST_SEEDS:
        for d in pi.TEST_DELAYS:
            for l in pi.TEST_LAYOUTS:
                for o in pi.ORDERS:
                    seeds_list.append(s)
                    delays_list.append(d)
                    layouts_list.append(l)
                    orders_list.append(o)
    n = len(seeds_list)
    dim = pi.EXPECTED_VEC_DIM
    seq_len = pi.EXPECTED_MAX_SEQ_LEN

    seed_arr = np.asarray(seeds_list, dtype=np.int32)
    delay_arr = np.asarray(delays_list, dtype=np.int32)
    layout_arr = np.asarray(layouts_list, dtype=np.int32)
    order_arr = np.asarray(orders_list, dtype=np.int32)

    rng = np.random.default_rng(12345)
    x = np.zeros((n, seq_len, dim), dtype=np.float32)
    mask = np.zeros((n, seq_len), dtype=bool)
    for i in range(n):
        valid_len = int(delay_arr[i]) + 3
        mask[i, :valid_len] = True
        x[i, :valid_len, :] = rng.normal(size=(valid_len, dim)).astype(np.float32)

    future = rng.normal(size=(n, 2, dim)).astype(np.float32)
    labels = np.tile(np.array([[0, 1]], dtype=np.int32), (n, 1))
    row_idx = np.arange(n)[:, None]
    goals = future[row_idx, labels].astype(np.float32)

    audit: dict[str, np.ndarray] = {
        "x": x,
        "mask": mask,
        "future": future,
        "goals": goals,
        "labels": labels,
        "seed": seed_arr,
        "delay": delay_arr,
        "layout": layout_arr,
        "order": order_arr,
    }

    arms_scores: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for arm in pi.ARMS:
        arms_scores[arm] = {}
        for s in pi.MODEL_SEEDS:
            prefix = f"{arm}_s{s}__"
            if passing:
                tf = future.copy()
                tg = goals.copy()
                preds = tf + 0.01 * rng.normal(size=tf.shape).astype(np.float32)
                sl = np.zeros((n, 2, 2), dtype=np.float32)
                sl[:, 0, 0] = 2.0
                sl[:, 1, 1] = 2.0
            else:
                tf = np.zeros((n, 2, dim), dtype=np.float32)
                tg = np.zeros((n, 2, dim), dtype=np.float32)
                preds = np.zeros((n, 2, dim), dtype=np.float32)
                sl = np.zeros((n, 2, 2), dtype=np.float32)

            audit[prefix + "preds"] = preds
            audit[prefix + "target_future"] = tf
            audit[prefix + "target_goals"] = tg
            audit[prefix + "sup_logits"] = sl

            cells: dict[str, dict[str, Any]] = {}
            for d in pi.TEST_DELAYS:
                for l in pi.TEST_LAYOUTS:
                    idx = (delay_arr == d) & (layout_arr == l)
                    cells[f"d{d}_l{l}"] = predictive_eval.score_cell(
                        preds[idx],
                        tf[idx],
                        tg[idx],
                        sl[idx],
                        labels[idx],
                        seed_arr[idx],
                    )
            arms_scores[arm][str(s)] = cells

    gate: dict[str, dict[str, Any]] = {}
    gate_passed = True
    for s in pi.MODEL_SEEDS:
        ok_s, reasons = predictive_eval.evaluate_gate_for_seed(
            arms_scores["jepa"][str(s)]
        )
        gate[str(s)] = {"passed": ok_s, "failures": reasons}
        gate_passed = gate_passed and ok_s

    scores = {
        "config": {
            "arms": list(pi.ARMS),
            "model_seeds": list(pi.MODEL_SEEDS),
            "test_seeds": [pi.TEST_SEEDS[0], pi.TEST_SEEDS[-1]],
            "delays": list(pi.TEST_DELAYS),
            "layouts": list(pi.TEST_LAYOUTS),
            "precision": "float32_highest",
        },
        "arms": arms_scores,
        "gate": gate,
        "gate_passed": gate_passed,
    }
    (root / "eval" / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    np.savez(root / "eval" / "audit.npz", **audit)
    return root


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def test_valid_passing_run_cli(tmp_path: Path) -> None:
    root = _make_valid_root(tmp_path, passing=True)
    ok, errors = pi.validate_run(root)
    assert ok, errors
    assert pi.main(["--root", str(root)]) == 0


def test_valid_negative_run_allowed(tmp_path: Path) -> None:
    root = _make_valid_root(tmp_path, passing=False)
    ok, errors = pi.validate_run(root)
    assert ok, errors
    assert pi.main(["--root", str(root)]) == 0


def test_missing_file_rejected(tmp_path: Path) -> None:
    root = _make_valid_root(tmp_path)
    (root / "eval" / "audit.npz").unlink()
    ok, errors = pi.validate_run(root)
    assert not ok
    assert any("audit.npz" in e for e in errors)


def test_wrong_fit_budget_and_checkpoint_metadata_rejected(tmp_path: Path) -> None:
    root = _make_valid_root(tmp_path)
    metrics_path = root / "fit" / "metrics.json"
    metrics = _read_json(metrics_path)
    metrics["config"]["steps"] = 100
    metrics["runs"]["jepa"]["11"]["checkpoint"] = ""
    metrics["runs"]["jepa"]["11"]["param_count"] = 12345
    metrics["runs"]["jepa"]["11"]["target_param_count"] = 12345
    metrics["runs"]["jepa"]["12"]["finite"] = False
    _write_json(metrics_path, metrics)

    ok, errors = pi.validate_run(root)
    assert not ok
    assert any("config.steps" in e for e in errors)
    assert any("checkpoint" in e for e in errors)
    assert any("param_count" in e for e in errors)
    assert any("target_param_count" in e for e in errors)
    assert any("finite" in e for e in errors)


def test_nonfinite_json_rejected(tmp_path: Path) -> None:
    root = _make_valid_root(tmp_path)
    metrics_path = root / "fit" / "metrics.json"
    metrics_path.write_text(
        metrics_path.read_text(encoding="utf-8").replace("0.2", "NaN", 1),
        encoding="utf-8",
    )
    ok, errors = pi.validate_run(root)
    assert not ok
    assert any("strict JSON" in e for e in errors)


def test_missing_cell_and_oob_group_count_rejected(tmp_path: Path) -> None:
    root = _make_valid_root(tmp_path)
    scores_path = root / "eval" / "scores.json"
    scores = _read_json(scores_path)
    del scores["arms"]["supervised"]["13"]["d3_l1"]
    scores["arms"]["jepa"]["11"]["d1_l0"]["match_groups"] = 33
    _write_json(scores_path, scores)

    ok, errors = pi.validate_run(root)
    assert not ok
    assert any("cells" in e for e in errors)
    assert any("out of [0, 32]" in e for e in errors)


def test_inconsistent_gate_flag_rejected(tmp_path: Path) -> None:
    root = _make_valid_root(tmp_path, passing=False)
    scores_path = root / "eval" / "scores.json"
    scores = _read_json(scores_path)
    scores["gate"]["11"]["passed"] = True
    scores["gate"]["11"]["failures"] = []
    _write_json(scores_path, scores)

    ok, errors = pi.validate_run(root)
    assert not ok
    assert any("disagrees with recomputed gate" in e for e in errors)


def test_nonfinite_audit_and_bad_order_rejected(tmp_path: Path) -> None:
    root = _make_valid_root(tmp_path)
    audit_path = root / "eval" / "audit.npz"
    with np.load(audit_path, allow_pickle=False) as data:
        arrays = {k: data[k].copy() for k in data.files}
    arrays["jepa_s11__preds"][0, 0, 0] = np.nan
    arrays["order"][1] = 0
    np.savez(audit_path, **arrays)

    ok, errors = pi.validate_run(root)
    assert not ok
    assert any("non-finite" in e for e in errors)
    assert any("orders !=" in e for e in errors)


def test_fake_passing_scores_on_degenerate_audit_rejected(tmp_path: Path) -> None:
    root = _make_valid_root(tmp_path, passing=True)
    audit_path = root / "eval" / "audit.npz"
    with np.load(audit_path, allow_pickle=False) as data:
        arrays = {k: data[k].copy() for k in data.files}
    for arm in pi.ARMS:
        for s in pi.MODEL_SEEDS:
            prefix = f"{arm}_s{s}__"
            arrays[prefix + "preds"][:] = 0.0
            arrays[prefix + "target_future"][:] = 0.0
            arrays[prefix + "target_goals"][:] = 0.0
            arrays[prefix + "sup_logits"][:] = 0.0
    np.savez(audit_path, **arrays)

    ok, errors = pi.validate_run(root)
    assert not ok
    assert any("recomputed=" in e for e in errors)


def test_malformed_raw_dataset_shapes_and_dtypes_rejected(tmp_path: Path) -> None:
    root = _make_valid_root(tmp_path)
    audit_path = root / "eval" / "audit.npz"
    with np.load(audit_path, allow_pickle=False) as data:
        arrays = {k: data[k].copy() for k in data.files}
    arrays["x"] = np.zeros((1,), dtype=np.float32)
    arrays["mask"] = np.ones((1,), dtype=bool)
    arrays["future"] = np.zeros((1,), dtype=np.float32)
    arrays["goals"] = np.zeros((1,), dtype=np.float32)
    arrays["labels"] = arrays["labels"].astype(np.int64)
    np.savez(audit_path, **arrays)

    ok, errors = pi.validate_run(root)
    assert not ok
    assert any("'x' shape" in e for e in errors)
    assert any("'mask' shape" in e for e in errors)
    assert any("'future' shape" in e for e in errors)
    assert any("'goals' shape" in e for e in errors)
    assert any("'labels' dtype" in e for e in errors)


def test_bad_padding_and_label_goal_mismatch_rejected(tmp_path: Path) -> None:
    root = _make_valid_root(tmp_path)
    audit_path = root / "eval" / "audit.npz"
    with np.load(audit_path, allow_pickle=False) as data:
        arrays = {k: data[k].copy() for k in data.files}
    # Row 0 has delay=1 -> valid_len=4 -> index 4 is padded.
    arrays["x"][0, 4, 0] = 1.0
    arrays["goals"][0, 0, :] += 1.0
    np.savez(audit_path, **arrays)

    ok, errors = pi.validate_run(root)
    assert not ok
    assert any("padded x entries are non-zero" in e for e in errors)
    assert any("goals do not match future[labels]" in e for e in errors)


def test_changed_encoded_goal_rejected_even_with_identical_scores(tmp_path):
    root = _make_valid_root(tmp_path)
    path = root / "eval" / "audit.npz"
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    arrays["jepa_s11__target_goals"][0, 0, 0] += np.float32(0.001)
    np.savez(path, **arrays)
    ok, errors = pi.validate_run(root)
    assert not ok
    assert errors == ["jepa_s11__encoded goals disagree with labeled targets"]
