"""Tests for J91 offline bundle save, load, validation, streaming, and saved audit."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import hub_leaf_check as hlc
from experiments import latent_inverse as li
from experiments import live_expression as le
from experiments import local_gap as lg
from experiments import offline_bundle as ob
from experiments import state_probes as sp

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "notes/results/offline-bundle.json"
OUT_MD = ROOT / "notes/results/offline-bundle.md"


def _build_temp_bundle(tmp_path: Path) -> tuple[Path, object]:
    base_system, training, _ = lg.fit_system_with_sigs(
        seed=ob.SEED, visual_seed=ob.VISUAL_SEED, tile_size=le.TILE_SIZE
    )
    inverse_map, _ = li.select_latent_inverses(
        base_system.navigator.codes, base_system.navigator.maps, base_system.missing_state, tol=ob.DEFAULT_TOL
    )
    action_candidates, _ = sp.derive_action_source_candidates(
        base_system.navigator.codes, base_system.navigator.maps, base_system.missing_state, tol=ob.DEFAULT_TOL
    )
    aux_maps, _topology, _ = hlc.fit_hub_leaf_maps(
        training,
        base_system.local_familiar,
        action_candidates,
        inverse_map,
        hub_width=ob.HUB_WIDTH,
        leaf_width=ob.LEAF_WIDTH,
        ridge=ob.AUX_RIDGE,
    )
    bundle_path = tmp_path / "bundle.npz"
    ob.save_bundle(bundle_path, base_system, aux_maps)
    return bundle_path, training


def test_load_bundle_no_fit_and_schema_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle_path, _ = _build_temp_bundle(tmp_path)

    def _forbid(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Fitting must not be called on load")

    monkeypatch.setattr(lg, "fit_system_with_sigs", _forbid)
    monkeypatch.setattr(hlc, "fit_hub_leaf_maps", _forbid)

    loaded = ob.load_bundle(bundle_path)
    assert loaded.aux_bytes == 8192
    assert loaded.config["schema_version"] == ob.SCHEMA_VERSION

    # Load raw dict for mutation tests.
    with np.load(bundle_path, allow_pickle=False) as d:
        raw = {k: d[k] for k in d.files}

    # Missing key
    bad = dict(raw)
    bad.pop("aux_map_0")
    p_bad = tmp_path / "missing.npz"
    np.savez(p_bad, **bad)
    with pytest.raises(ValueError, match="schema mismatch"):
        ob.load_bundle(p_bad)

    # Extra key
    bad = dict(raw)
    bad["extra"] = np.asarray(1, dtype=np.int32)
    p_extra = tmp_path / "extra.npz"
    np.savez(p_extra, **bad)
    with pytest.raises(ValueError, match="schema mismatch"):
        ob.load_bundle(p_extra)

    # Wrong schema version
    bad = dict(raw)
    bad["schema_version"] = np.asarray(999, dtype=np.int32)
    p_ver = tmp_path / "ver.npz"
    np.savez(p_ver, **bad)
    with pytest.raises(ValueError, match="Unsupported schema_version"):
        ob.load_bundle(p_ver)

    # Nonfinite array
    bad = dict(raw)
    bad_maps = bad["aux_map_0"].copy()
    bad_maps[0, 0] = np.nan
    bad["aux_map_0"] = bad_maps
    p_nan = tmp_path / "nan.npz"
    np.savez(p_nan, **bad)
    with pytest.raises(ValueError, match="finite"):
        ob.load_bundle(p_nan)

    # Unsorted vocabulary
    bad = dict(raw)
    bad["local_words"] = bad["local_words"][::-1]
    p_unsorted = tmp_path / "unsorted.npz"
    np.savez(p_unsorted, **bad)
    with pytest.raises(ValueError, match="sorted"):
        ob.load_bundle(p_unsorted)


def test_demo_stream_writes_ppm_per_segment_including_unknown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bundle_path, _ = _build_temp_bundle(tmp_path)

    known_dir = tmp_path / "known_tiles"
    assert ob.run_demo_from_bundle(bundle_path, "Paris", "German", known_dir) == 0
    known_out = capsys.readouterr().out
    assert "answer=" in known_out
    known_ppms = sorted(known_dir.glob("*.ppm"))
    assert len(known_ppms) >= 1
    assert f"visuals={len(known_ppms)} segments={len(known_ppms)}" in known_out

    unk_dir = tmp_path / "unk_tiles"
    assert ob.run_demo_from_bundle(bundle_path, "TotallyUnknownSrc99", "German", unk_dir) == 0
    unk_out = capsys.readouterr().out
    assert "answer=None" in unk_out
    unk_ppms = sorted(unk_dir.glob("*.ppm"))
    assert len(unk_ppms) == 1
    assert "visuals=1 segments=1" in unk_out


def test_saved_json_independent_audit_and_gates() -> None:
    assert OUT_JSON.is_file() and 0 < OUT_JSON.stat().st_size < 1_000_000
    assert OUT_MD.is_file()
    raw_text = OUT_JSON.read_text()
    md_text = OUT_MD.read_text()
    assert "/home/" not in raw_text and "/run/media/" not in raw_text
    assert "/home/" not in md_text and "/run/media/" not in md_text

    report = json.loads(raw_text)
    cfg = report["config"]
    assert (cfg["nav_seed"], cfg["visual_seed"], cfg["depth"]) == (23, 25, 2)
    assert cfg["aux_bytes"] == 8192
    assert report["weights"]["bundle_file_bytes"] < ob.MAX_BUNDLE_BYTES

    counts = {c: Counter() for c in ("clean", "unknown_source", "unknown_exemplar")}
    assert len(report["cases"]) == 320
    all_exact = True
    all_paired = True
    for idx, row in enumerate(report["cases"]):
        qid, cat, outcome, ans_m, txt_m, tile_m, paired, nseg = row
        assert qid == idx
        assert nseg > 0
        counts[cat].update([outcome, "total"])
        if not (ans_m and txt_m and tile_m):
            all_exact = False
        if not paired:
            all_paired = False

    for cat in ("clean", "unknown_source", "unknown_exemplar"):
        assert Counter(report["summary"][cat]) == counts[cat]

    assert report["gates"]["bundle_under_1_2_mib"] is True
    assert report["gates"]["child_matches_parent_exact"] is all_exact is True
    assert report["gates"]["every_segment_paired"] is all_paired is True
    assert report["gates"]["clean_240_correct"] is True
    assert report["gates"]["unknown_80_abstain"] is True
    assert report["gates"]["passed"] is True
