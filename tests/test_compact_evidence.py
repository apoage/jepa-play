"""CPU unit tests for compact compiled evidence sidecar (J31)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from experiments import compact_evidence as ce
from experiments import live_expression, own_reads


def _sample_evidence(system: live_expression.LiveSystem, **overrides) -> dict:
    ev = {
        "version": ce.SCHEMA_VERSION,
        "seed": ce.SEED,
        "nav_seed": live_expression.SEED,
        "visual_seed": live_expression.VISUAL_SEED,
        "tile_size": live_expression.TILE_SIZE,
        "perm": [int(x) for x in system.perm],
        "cue": "capital",
        "threshold": 0.2,
        "n_states": int(system.navigator.codes.shape[0]),
        "state_ids": {
            "Iceland": 0,
            "Reykjavik": 1,
            "Icelandic": 2,
            "Croatia": 0,
            "Zagreb": 1,
            "Croatian": 2,
        },
        "accepted_adj_pairs": [
            ["Iceland", "Icelandic"],
            ["Croatia", "Croatian"],
        ],
        "accepted_cap_pairs": [
            ["Iceland", "Reykjavik"],
            ["Croatia", "Zagreb"],
        ],
    }
    ev.update(overrides)
    return ev


@pytest.fixture(scope="module")
def system() -> live_expression.LiveSystem:
    return live_expression.fit_system(
        seed=live_expression.SEED, visual_seed=live_expression.VISUAL_SEED
    )


def test_accepts_valid_and_rejects_deleted_rows(system: live_expression.LiveSystem):
    ev = _sample_evidence(system)
    facts = [["Iceland", "Reykjavik", "Icelandic"]]
    mem = ce.CompiledEvidenceMemory(facts, ev)

    assert mem.lookup(0, "Iceland") == "Reykjavik"
    assert mem.lookup(1, "Reykjavik") == "Iceland"
    assert mem.lookup(2, "Iceland") == "Icelandic"
    assert mem.lookup(3, "Icelandic") == "Iceland"

    # Deleted country/city/adjective must never be answered from the sidecar.
    assert mem.lookup(0, "Croatia") is None
    assert mem.lookup(1, "Zagreb") is None
    assert mem.lookup(2, "Croatia") is None
    assert mem.lookup(3, "Croatian") is None


def test_rejects_ambiguity_both_directions(system: live_expression.LiveSystem):
    ev = _sample_evidence(
        system,
        accepted_cap_pairs=[
            ["Iceland", "Reykjavik"],
            ["Croatia", "Reykjavik"],
        ],
        accepted_adj_pairs=[
            ["Iceland", "Icelandic"],
            ["Croatia", "Icelandic"],
        ],
    )
    facts = [
        ["Iceland", "Reykjavik", "Icelandic"],
        ["Croatia", "Reykjavik", "Icelandic"],
    ]
    mem = ce.CompiledEvidenceMemory(facts, ev)

    # Ambiguous forward and reverse links must be rejected.
    assert mem.lookup(0, "Iceland") is None
    assert mem.lookup(1, "Reykjavik") is None
    assert mem.lookup(2, "Iceland") is None
    assert mem.lookup(3, "Icelandic") is None
    assert mem.flagged >= 2


def test_rejects_unknown_and_unlisted_pairs(system: live_expression.LiveSystem):
    ev = _sample_evidence(system)
    # Swapped facts are present in memory but not in accepted pairs.
    facts = [
        ["Iceland", "Zagreb", "Croatian"],
        ["Croatia", "Reykjavik", "Icelandic"],
    ]
    mem = ce.CompiledEvidenceMemory(facts, ev)

    assert mem.lookup(0, "Iceland") is None
    assert mem.lookup(1, "Zagreb") is None
    assert mem.lookup(2, "Iceland") is None
    assert mem.lookup(3, "Croatian") is None
    assert mem.lookup(0, "Atlantis") is None


def test_validate_evidence_rejects_mismatches(system: live_expression.LiveSystem):
    good = _sample_evidence(system)
    ce.validate_evidence(good, system)

    bad_cases = [
        {"version": 999},
        {"perm": [0, 1, 2, 3]},
        {"nav_seed": 999},
        {"visual_seed": 999},
        {"tile_size": 32},
        {"n_states": 99},
        {"state_ids": {"Iceland": 99}},
    ]
    for patch in bad_cases:
        with pytest.raises(ValueError):
            ce.validate_evidence(_sample_evidence(system, **patch), system)

    missing_key = _sample_evidence(system)
    del missing_key["perm"]
    with pytest.raises(ValueError):
        ce.validate_evidence(missing_key, system)


def test_missing_files_fail_without_fallback(tmp_path: Path):
    ev_path = tmp_path / "missing_evidence.json"
    facts_path = tmp_path / "facts.json"
    facts_path.write_text(json.dumps([["Iceland", "Reykjavik", "Icelandic"]]), encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        ce.run_demo("Iceland", "German", ev_path, facts_path=facts_path)

    ev_path.write_text("{}", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        ce.run_demo("Iceland", "German", ev_path, facts_path=tmp_path / "no_facts.json")


def test_demo_uses_no_external_vector_loader(
    system: live_expression.LiveSystem, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    ev_path = tmp_path / "evidence.json"
    facts_path = tmp_path / "facts.json"
    ev_path.write_bytes(ce.serialize_evidence(_sample_evidence(system)))
    facts_path.write_text(json.dumps([["Iceland", "Reykjavik", "Icelandic"]]), encoding="utf-8")

    def _forbid(*args, **kwargs):
        raise AssertionError("external vector loader must not be called in --demo")

    monkeypatch.setattr(own_reads, "load_context_vectors", _forbid)
    monkeypatch.setattr(np, "load", _forbid)

    rc = ce.run_demo("Iceland", "German", ev_path, facts_path=facts_path)
    out = capsys.readouterr().out
    assert rc == 0
    assert "visuals=" in out
    assert "segments=" in out


def test_state_adapters_preserve_state_ids(system: live_expression.LiveSystem):
    ev = _sample_evidence(system)
    centered, centroids = ce.make_state_adapters(ev)
    for name, expected_sid in ev["state_ids"].items():
        got = own_reads.estimate_state(name, centered, centroids)
        assert got == expected_sid


def test_saved_benchmark_against_prior_runs():
    folder = Path(__file__).resolve().parents[1] / "notes/results"
    report = json.loads((folder / "compact-evidence.json").read_text())
    j28 = json.loads((folder / "checked-stream.json").read_text())
    j30 = json.loads((folder / "missing-row.json").read_text())
    counts = report["counts"]
    assert report["j28_stores"] == j28["summaries"]["checked"]
    assert counts["j28_tasks"] == sum(map(len, j28["traces"]["checked"].values())) == 1320
    assert counts["empty_store_queries"] == 330
    assert counts["j30_ordered_pairs"] == 55 * 54
    for field in ("clean_fwd", "clean_inv", "false_fwd", "false_inv", "deleted_answers"):
        assert counts["j30_" + field] == j30["stats"]["mitigation"][field]
    assert 0 < report["sizes"]["evidence_bytes"] <= 65536
    assert counts["empty_store_answers"] == 0
    assert counts["j28_answer_mismatches"] == counts["j28_call_mismatches"] == 0
    assert all(r["visual_ids_match"] for r in report["j28_stores"].values())
    assert all(report["gates"].values())
