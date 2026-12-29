"""Mock tests for experiments.single_panel (no real data, no GPU)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from experiments import single_panel


EXPECTED_CONDITIONS = (
    ("pulse", "retain"),
    ("pulse", "revise"),
    ("erased", "revise"),
    ("sustained", "retain"),
    ("sustained", "revise"),
)


def _fake_model_table(tmp_path: Path):
    in_dir = tmp_path / "in"
    fit_dir = tmp_path / "fit"
    in_dir.mkdir()
    fit_dir.mkdir()
    return in_dir, fit_dir


def test_runs_all_three_arms_with_five_conditions_and_same_frozen_params(tmp_path: Path):
    in_dir, fit_dir = _fake_model_table(tmp_path)
    out_dir = tmp_path / "out"

    loaded = []
    episode_calls = []
    panel_calls = []

    def fake_load(ns):
        params = {"w": np.array([float(len(loaded))], dtype=np.float32)}
        step = object()
        label = f"lbl_{ns.register.stem}"
        loaded.append((ns.model, ns.register, params, step, label))
        return params, step, label

    def fake_episodes(params, step, label, seeds, conditions=()):
        episode_calls.append((params, step, label, list(seeds), tuple(conditions)))
        for schedule, relation in conditions:
            yield {
                "policy": label,
                "seed": int(seeds[0]),
                "schedule": schedule,
                "relation": relation,
            }

    def fake_run_panel(params, step, *, model, checkpoint_label, out_dir, seeds):
        panel_calls.append((params, step, model, checkpoint_label, Path(out_dir), list(seeds)))
        Path(out_dir).mkdir(parents=True, exist_ok=False)
        return {"ok": True, "model": model}

    with (
        patch.object(single_panel.panel, "_load_model", side_effect=fake_load),
        patch.object(
            single_panel.panel,
            "numeric_tree_digest",
            side_effect=lambda p: f"d:{p['w'].item()}",
        ),
        patch.object(single_panel.revision_memory, "episodes", side_effect=fake_episodes),
        patch.object(single_panel.panel, "run_panel", side_effect=fake_run_panel),
    ):
        rc = single_panel.main([str(in_dir), str(fit_dir), str(out_dir), "--seeds", "11"])

    assert rc == 0
    assert [(m, p.name) for m, p, *_ in loaded] == [
        ("dual", "gate.npz"),
        ("register", "mixed.npz"),
        ("register", "pulse.npz"),
    ]
    assert loaded[0][1].parent == in_dir
    assert loaded[1][1].parent == fit_dir
    assert loaded[2][1].parent == fit_dir

    assert len(episode_calls) == 3
    assert len(panel_calls) == 3
    for idx, arm in enumerate(("dual", "mixed", "pulse")):
        _, _, orig_params, orig_step, orig_label = loaded[idx]
        ep_params, ep_step, ep_label, ep_seeds, ep_conds = episode_calls[idx]
        pn_params, pn_step, pn_model, pn_label, pn_out, pn_seeds = panel_calls[idx]

        # Exact same frozen params and step object passed to both calls
        assert ep_params is orig_params
        assert pn_params is orig_params
        assert ep_step is orig_step
        assert pn_step is orig_step
        assert ep_label == orig_label
        assert pn_label == orig_label
        assert ep_seeds == [11]
        assert pn_seeds == [11]
        assert ep_conds == EXPECTED_CONDITIONS
        assert pn_out == out_dir / arm / "panel"
        assert pn_out.is_dir()

        rows_path = out_dir / arm / "rows.jsonl"
        rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
        assert [(r["schedule"], r["relation"]) for r in rows] == list(EXPECTED_CONDITIONS)


def test_digest_guard_raises_if_weights_change(tmp_path: Path):
    in_dir, fit_dir = _fake_model_table(tmp_path)
    out_dir = tmp_path / "out"
    params = {"w": np.array([1.0], dtype=np.float32)}

    def mutating_episodes(p, step, label, seeds, conditions=()):
        p["w"][0] = 99.0
        yield {"schedule": "pulse", "relation": "retain"}

    with (
        patch.object(single_panel.panel, "_load_model", return_value=(params, object(), "lbl")),
        patch.object(
            single_panel.panel,
            "numeric_tree_digest",
            side_effect=lambda p: f"d:{p['w'].item()}",
        ),
        patch.object(single_panel.revision_memory, "episodes", side_effect=mutating_episodes),
        patch.object(single_panel.panel, "run_panel", return_value={}),
    ):
        with pytest.raises(RuntimeError, match="Frozen weights changed"):
            single_panel.run_single_panel(in_dir, fit_dir, out_dir, seeds=(11,))


def test_refuses_existing_output_directory(tmp_path: Path):
    in_dir, fit_dir = _fake_model_table(tmp_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    with pytest.raises(FileExistsError):
        single_panel.run_single_panel(in_dir, fit_dir, out_dir, seeds=(11,))
