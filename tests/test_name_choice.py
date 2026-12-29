"""CPU-only mock tests for experiments.name_choice (J703)."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from experiments import name_choice


def _make_mock_datasets(vec_dim: int = 4) -> dict[str, dict[str, np.ndarray]]:
    """Build 4 aligned synthetic datasets with exact 92-group structure."""
    rng = np.random.default_rng(703)
    seeds = list(range(702000, 702023))
    rows = list(product(seeds, name_choice.EXPECTED_DELAYS, name_choice.EXPECTED_LAYOUTS, name_choice.EXPECTED_ORDERS))
    n = len(rows)
    assert n == name_choice.EXPECTED_ROWS

    x = np.zeros((n, 6, vec_dim), dtype=np.float32)
    mask = np.zeros((n, 6), dtype=bool)
    future = np.zeros((n, 2, vec_dim), dtype=np.float32)
    goals_exact = np.zeros((n, 2, vec_dim), dtype=np.float32)
    goals_alt = np.zeros((n, 2, vec_dim), dtype=np.float32)
    goals_shuf = np.zeros((n, 2, vec_dim), dtype=np.float32)
    goals_rand = np.zeros((n, 2, vec_dim), dtype=np.float32)
    labels = np.zeros((n, 2), dtype=np.int32)
    seed_arr = np.zeros((n,), dtype=np.int32)
    delay_arr = np.zeros((n,), dtype=np.int32)
    layout_arr = np.zeros((n,), dtype=np.int32)
    order_arr = np.zeros((n,), dtype=np.int32)

    # Distinct unit orthogonal-ish vectors in 4D for easy exact/alt separation
    e0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    e1 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    e0_alt = np.array([0.9, 0.1, 0.0, 0.0], dtype=np.float32)
    e0_alt /= np.linalg.norm(e0_alt)
    e1_alt = np.array([0.1, 0.9, 0.0, 0.0], dtype=np.float32)
    e1_alt /= np.linalg.norm(e1_alt)

    for i, (s, d, l, o) in enumerate(rows):
        seed_arr[i] = s
        delay_arr[i] = d
        layout_arr[i] = l
        order_arr[i] = o
        seq_len = 3 + d
        mask[i, :seq_len] = True

        if o == 0:
            p0, p1 = e0, e1
            labels[i] = np.array([0, 1], dtype=np.int32)
        else:
            p0, p1 = e1, e0
            labels[i] = np.array([1, 0], dtype=np.int32)

        x[i, 1 + l] = p0
        x[i, 2 + l] = p1
        future[i, 0] = p0
        future[i, 1] = p1

        goals_exact[i, 0] = e0
        goals_exact[i, 1] = e1
        goals_alt[i, 0] = e0_alt
        goals_alt[i, 1] = e1_alt
        # Shuffled swaps the two goals so direct cosine fails
        goals_shuf[i, 0] = e1
        goals_shuf[i, 1] = e0
        r0 = rng.standard_normal(vec_dim).astype(np.float32)
        r1 = rng.standard_normal(vec_dim).astype(np.float32)
        goals_rand[i, 0] = r0 / np.linalg.norm(r0)
        goals_rand[i, 1] = r1 / np.linalg.norm(r1)

    base = {
        "x": x,
        "mask": mask,
        "future": future,
        "labels": labels,
        "seed": seed_arr,
        "delay": delay_arr,
        "layout": layout_arr,
        "order": order_arr,
    }
    return {
        "exact": {**base, "goals": goals_exact},
        "alternate": {**base, "goals": goals_alt},
        "shuffled": {**base, "goals": goals_shuf},
        "random": {**base, "goals": goals_rand},
    }


def _save_datasets(data_dir: Path, datasets: dict[str, dict[str, np.ndarray]]) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for mode, ds in datasets.items():
        np.savez(data_dir / f"{mode}.npz", **ds)


def test_validate_dataset_and_alignment() -> None:
    datasets = _make_mock_datasets()
    for mode, ds in datasets.items():
        name_choice.validate_dataset(ds, mode=mode)
    name_choice.validate_modes_aligned(datasets)

    # Non-finite fails
    bad = {**datasets["exact"], "goals": datasets["exact"]["goals"].copy()}
    bad["goals"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        name_choice.validate_dataset(bad, mode="exact")

    # Wrong row count fails
    short = {k: v[:-1] for k, v in datasets["exact"].items()}
    with pytest.raises(ValueError, match="Expected 184 rows"):
        name_choice.validate_dataset(short, mode="exact")

    # Misaligned labels fail
    misaligned = dict(datasets)
    flipped = {**datasets["alternate"], "labels": 1 - datasets["alternate"]["labels"]}
    misaligned["alternate"] = flipped
    with pytest.raises(ValueError, match="does not match"):
        name_choice.validate_modes_aligned(misaligned)


def test_score_direct_cosine_and_ties() -> None:
    datasets = _make_mock_datasets()
    ds = datasets["exact"]
    ok = name_choice.score_direct_cosine(ds["x"], ds["goals"], ds["labels"], ds["layout"])
    passed, total = name_choice.count_strict_cell_groups(
        ok, ds["seed"], ds["delay"], ds["layout"]
    )
    assert (passed, total) == (92, 92)

    # Tie must fail
    goals_tie = ds["goals"].copy()
    goals_tie[0, 0] = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    ok_tie = name_choice.score_direct_cosine(ds["x"], goals_tie, ds["labels"], ds["layout"])
    assert not ok_tie[0]
    passed_tie, _ = name_choice.count_strict_cell_groups(
        ok_tie, ds["seed"], ds["delay"], ds["layout"]
    )
    assert passed_tie == 91

    # Shuffled fails
    ds_s = datasets["shuffled"]
    ok_s = name_choice.score_direct_cosine(ds_s["x"], ds_s["goals"], ds_s["labels"], ds_s["layout"])
    passed_s, _ = name_choice.count_strict_cell_groups(
        ok_s, ds_s["seed"], ds_s["delay"], ds_s["layout"]
    )
    assert passed_s == 0


def test_score_mode_outputs_and_shuffled_action_mapping() -> None:
    datasets = _make_mock_datasets()
    ds = datasets["exact"]
    n = ds["x"].shape[0]
    sup_logits = np.zeros((n, 2, 2), dtype=np.float32)
    for i in range(n):
        for g in (0, 1):
            sup_logits[i, g, ds["labels"][i, g]] = 1.0

    # Correct action mapping
    out_ok = {
        "preds": ds["future"],
        "target_goals": ds["goals"],
        "sup_logits": sup_logits,
    }
    res = name_choice.score_mode_outputs(out_ok, ds)
    assert res["total_groups"] == 92
    assert res["choice_groups"] == 92
    assert res["rev_choice_groups"] == 0
    assert res["supervised_groups"] == 92
    assert res["supervised_item_acc"] == pytest.approx(1.0)

    # Shuffled/reversed action mapping fails choice_groups, passes rev_choice_groups
    out_rev = {
        "preds": ds["future"][:, ::-1, :],
        "target_goals": ds["goals"],
        "sup_logits": sup_logits,
    }
    res_rev = name_choice.score_mode_outputs(out_rev, ds)
    assert res_rev["choice_groups"] == 0
    assert res_rev["rev_choice_groups"] == 92


def test_evaluate_seed_gate_thresholds() -> None:
    def _scores(alt: int, exact: int, shuf: int, rand: int) -> dict[str, dict[str, int]]:
        return {
            "alternate": {"choice_groups": alt},
            "exact": {"choice_groups": exact},
            "shuffled": {"choice_groups": shuf},
            "random": {"choice_groups": rand},
        }

    ok, failures = name_choice.evaluate_seed_gate(_scores(69, 82, 46, 46))
    assert ok and failures == []

    ok, failures = name_choice.evaluate_seed_gate(_scores(68, 82, 40, 40))
    assert not ok and any("alternate 68 < 69" in f for f in failures)

    ok, failures = name_choice.evaluate_seed_gate(_scores(70, 81, 40, 40))
    assert not ok and any("exact 81 < 82" in f for f in failures)

    ok, failures = name_choice.evaluate_seed_gate(_scores(69, 82, 47, 40))
    assert not ok and any("alternate-shuffled 22 < 23" in f for f in failures)

    ok, failures = name_choice.evaluate_seed_gate(_scores(69, 82, 40, 47))
    assert not ok and any("alternate-random 22 < 23" in f for f in failures)


def test_evaluate_end_to_end_with_mocks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    datasets = _make_mock_datasets()
    data_dir = tmp_path / "data"
    root_dir = tmp_path / "root"
    out_dir = tmp_path / "out"
    _save_datasets(data_dir, datasets)

    seen_paths: list[Path] = []

    def mock_loader(path: Path):
        seen_paths.append(path)
        return {"w": np.zeros((1,), dtype=np.float32)}, {"t": np.zeros((1,), dtype=np.float32)}

    def mock_runner(params, target, ds):
        n = ds["x"].shape[0]
        sup_logits = np.zeros((n, 2, 2), dtype=np.float32)
        for i in range(n):
            for g in (0, 1):
                sup_logits[i, g, ds["labels"][i, g]] = 1.0
        return {
            "preds": ds["future"],
            "target_goals": ds["goals"],
            "sup_logits": sup_logits,
        }

    results = name_choice.evaluate(
        data_dir,
        root_dir,
        out_dir,
        loader=mock_loader,
        runner=mock_runner,
    )

    assert len(seen_paths) == len(name_choice.WIDTHS) * len(name_choice.ARMS) * len(name_choice.MODEL_SEEDS)
    json_path = out_dir / "scores.json"
    assert json_path.is_file()
    loaded = json.loads(json_path.read_text())
    assert loaded["direct_cosine"]["exact"]["choice_groups"] == 92
    assert loaded["direct_cosine"]["alternate"]["choice_groups"] == 92
    assert loaded["direct_cosine"]["shuffled"]["choice_groups"] == 0
    assert loaded["passing_widths"] == list(name_choice.WIDTHS)
    assert results["widths"]["w38_n128"]["arms"]["jepa"]["11"]["exact"]["choice_groups"] == 92

    # CLI smoke with monkeypatched loader/runner
    monkeypatch.setattr(name_choice.predictive_eval, "load_checkpoint", mock_loader)
    monkeypatch.setattr(name_choice.predictive_eval, "run_policy", mock_runner)
    out_file = tmp_path / "cli_scores.json"
    rc = name_choice.main(["--data", str(data_dir), "--root", str(root_dir), "--out", str(out_file)])
    assert rc == 0
    assert out_file.is_file()
