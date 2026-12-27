"""DEV unit tests for experiments.integrated_revision (J431)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jax.numpy as jnp
import pytest

from experiments import answer_skip, integrated_revision, memory_fit


def _dev_fits(seeds=(1402, 1403)):
    return {f"rotated_{s}": memory_fit.init_memory_params(s) for s in seeds}


def test_evaluate_dev_all_variants_and_schema():
    fits = _dev_fits(seeds=(1402, 1403))
    result = integrated_revision.evaluate(
        fits=fits,
        seed=1402,
        n=2,
        delays=(1, 2, 3),
        fit_seeds=(1402, 1403),
    )
    records = result["records"]
    # 3 variants * 2 seeds * (n=2 * delays=3 * sides=2 * kinds=3) = 6 * 36 = 216
    assert len(records) == 216

    seen_variants = set()
    seen_policies = set()
    required_keys = {
        "policy",
        "variant",
        "fit_seed",
        "key",
        "expert",
        "actions",
        "outcomes",
        "ops",
        "budget",
        "raw_success",
        "efficient_success",
        "rejected_answer",
        "invalid",
        "read_failed",
        "timed_out",
        "exact",
        "first_deviation",
        "replay_ok",
    }
    for rec in records:
        assert required_keys.issubset(rec.keys())
        seen_variants.add(rec["variant"])
        seen_policies.add(rec["policy"])
        assert rec["replay_ok"] is True

    assert seen_variants == {"control", "constant", "aligned"}
    assert seen_policies == {"rotated_1402", "rotated_1403"}
    assert result["summary"]["experiment_id"] == "J431-integrated-revision"


def test_evaluate_validates_alignment_and_keys():
    fits = _dev_fits(seeds=(1402, 1403))
    # Wrong keys rejected
    with pytest.raises(ValueError, match="Expected fit keys"):
        integrated_revision.evaluate(
            fits={"wrong_1402": fits["rotated_1402"]},
            seed=1402,
            n=1,
            delays=(1,),
            fit_seeds=(1402, 1403),
        )

    # Corrupted alignment rejected
    bad_params = dict(fits["rotated_1402"])
    bad_params["w1"] = bad_params["w1"].at[0, 0].set(999.0)
    bad_fits = {"rotated_1402": bad_params, "rotated_1403": fits["rotated_1403"]}
    with pytest.raises(ValueError, match="canonical aligned rows"):
        integrated_revision.evaluate(
            fits=bad_fits,
            seed=1402,
            n=1,
            delays=(1,),
            fit_seeds=(1402, 1403),
        )


def test_offline_read_guard():
    """Verify READ action (6) terminates immediately with read_failed=True."""
    fits = _dev_fits(seeds=(1402,))

    def _always_read(params, obs, state, *, variant):
        return SimpleNamespace(
            state=state,
            action=jnp.int32(6),
            margin=jnp.float32(1.0),
        )

    with patch.object(answer_skip, "step", side_effect=_always_read):
        result = integrated_revision.evaluate(
            fits=fits,
            seed=1402,
            n=1,
            delays=(1,),
            fit_seeds=(1402,),
            variants=("aligned",),
        )

    assert len(result["records"]) == 6
    for rec in result["records"]:
        assert rec["read_failed"] is True
        assert rec["actions"] == [6]
        assert rec["outcomes"] == []
        assert rec["raw_success"] is False
        assert rec["efficient_success"] is False
        assert rec["replay_ok"] is True


def test_cli_refuses_overwrite_and_writes_jsonl(tmp_path: Path):
    out_file = tmp_path / "rev.jsonl"
    out_file.write_text("existing\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="already exists"):
        integrated_revision.main(
            ["--root", str(tmp_path), "--out", str(out_file), "--held-out"]
        )

    # Fresh output with mocked coordinate_fit.load_all and small grid
    new_out = tmp_path / "fresh.jsonl"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"identity": True}))
    with pytest.raises(ValueError, match="identity=False"):
        integrated_revision.main(["--root", str(tmp_path), "--out", str(new_out), "--held-out"])
    manifest.write_text(json.dumps({"identity": False}))
    fake_coord = SimpleNamespace(load_all=lambda _root: _dev_fits(seeds=(1402,)))
    fake_result = {
        "records": [
            {"policy": "rotated_1402", "variant": "control", "key": [0, 1, 0, 0]},
        ]
    }
    with patch.object(integrated_revision, "_load_coordinate_fit", return_value=fake_coord), \
         patch.object(integrated_revision, "evaluate", return_value=fake_result):
        rc = integrated_revision.main(
            ["--root", str(tmp_path), "--out", str(new_out), "--held-out"]
        )
    assert rc == 0
    lines = [json.loads(line) for line in new_out.read_text(encoding="utf-8").splitlines()]
    assert lines == fake_result["records"]
