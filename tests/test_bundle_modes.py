"""Tests for J92 bundle modes (offline vs connected J31 retrieval)."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import bundle_modes as bm
from experiments import compact_evidence as ce
from experiments import hub_leaf_check as hlc
from experiments import latent_inverse as li
from experiments import live_expression as le
from experiments import local_gap as lg
from experiments import offline_bundle as ob
from experiments import state_probes as sp

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "notes/results/bundle-modes.json"
OUT_MD = ROOT / "notes/results/bundle-modes.md"


def _synthetic_codes_maps(perm: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray, int]:
    # States: 0=country, 1=capital, 2=adjective, 3=missing
    codes = np.eye(4, dtype=np.float32)
    maps = np.zeros((4, 4, 4), dtype=np.float32)
    transitions = {
        0: (0, 1),
        1: (1, 0),
        2: (0, 2),
        3: (2, 0),
    }
    for orig, (src, dst) in transitions.items():
        opaque = perm[orig]
        maps[opaque, src, dst] = 1.0
        maps[opaque, 3, 3] = 1.0
    return codes, maps, 3


def _synthetic_evidence(perm: list[int]) -> dict:
    return {
        "version": ce.SCHEMA_VERSION,
        "seed": ce.SEED,
        "nav_seed": le.SEED,
        "visual_seed": le.VISUAL_SEED,
        "tile_size": le.TILE_SIZE,
        "perm": perm,
        "cue": "capital",
        "threshold": 0.5,
        "n_states": 4,
        "state_ids": {
            "C1": 0, "C2": 0, "C3": 0,
            "K1": 1, "K2": 1, "K3": 1,
            "A1": 2, "A2": 2, "A3": 2,
        },
        "accepted_cap_pairs": [["C1", "K1"], ["C2", "K2"], ["C3", "K3"]],
        "accepted_adj_pairs": [["C1", "A1"], ["C2", "A2"], ["C3", "A3"]],
    }


def test_inferred_mapping_independent_of_perm() -> None:
    true_perm = (2, 0, 3, 1)
    codes, maps, missing_state = _synthetic_codes_maps(true_perm)
    ev_no_perm = _synthetic_evidence([0, 1, 2, 3])
    del ev_no_perm["perm"]

    role_states = bm.infer_role_states(ev_no_perm)
    assert role_states == (0, 1, 2)
    inferred = bm.derive_action_perm(codes, maps, missing_state, role_states, tol=0.1)
    assert inferred == true_perm

    # Even with a wrong perm in evidence, raw inference returns the true_perm from maps.
    ev_wrong = _synthetic_evidence([0, 1, 2, 3])
    assert bm.derive_action_perm(codes, maps, missing_state, bm.infer_role_states(ev_wrong)) == true_perm


def test_fail_closed_ties_non_distinct_and_mismatch() -> None:
    # Tie in capital role state
    ev_tie = _synthetic_evidence([0, 1, 2, 3])
    ev_tie["state_ids"]["K2"] = 2
    ev_tie["accepted_cap_pairs"] = [["C1", "K1"], ["C2", "K2"]]
    with pytest.raises(ValueError, match="tie"):
        bm.infer_role_states(ev_tie)

    # Non-distinct winners (capital == country)
    ev_dup = _synthetic_evidence([0, 1, 2, 3])
    ev_dup["state_ids"]["K1"] = 0
    ev_dup["state_ids"]["K2"] = 0
    ev_dup["state_ids"]["K3"] = 0
    with pytest.raises(ValueError, match="distinct"):
        bm.infer_role_states(ev_dup)

    # Missing transition in maps
    codes, maps, missing_state = _synthetic_codes_maps((2, 0, 3, 1))
    bad_maps = maps.copy()
    bad_maps[2] = 0.0
    with pytest.raises(ValueError, match="unique opaque action"):
        bm.derive_action_perm(codes, bad_maps, missing_state, (0, 1, 2), tol=0.1)

    # Mismatch between inferred perm and evidence["perm"] in connect_evidence
    class _StubNav:
        pass

    stub_nav = _StubNav()
    stub_nav.codes = codes
    stub_nav.maps = maps
    stub_sys = le.LiveSystem(
        navigator=stub_nav,  # type: ignore[arg-type]
        missing_state=missing_state,
        local_familiar=None,  # type: ignore[arg-type]
        local_vocab=set(),
        estimate_local=lambda _w: None,
        perm=np.arange(4, dtype=np.int32),
        renderer=None,  # type: ignore[arg-type]
    )
    ev_mismatch = _synthetic_evidence([0, 1, 2, 3])
    with pytest.raises(ValueError, match="perm mismatch"):
        bm.connect_evidence(stub_sys, ev_mismatch)


def test_offline_demo_isolation_and_ppm_per_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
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

    real_read_text = Path.read_text

    def _guarded_read_text(self: Path, *args: object, **kwargs: object) -> str:
        name = self.name.lower()
        if "evidence" in name or "atlas" in name:
            raise AssertionError(f"Offline demo must not open {self}")
        return real_read_text(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "read_text", _guarded_read_text)
    out_dir = tmp_path / "tiles"
    assert bm.run_demo(bundle_path, "Paris", "German", output_dir=out_dir) == 0
    out = capsys.readouterr().out
    ppms = sorted(out_dir.glob("*.ppm"))
    assert len(ppms) >= 1
    assert f"visuals={len(ppms)} segments={len(ppms)}" in out


def test_saved_json_independent_audit_and_gates() -> None:
    assert OUT_JSON.is_file() and 0 < OUT_JSON.stat().st_size < 1_000_000
    assert OUT_MD.is_file()
    raw_text = OUT_JSON.read_text(encoding="utf-8")
    md_text = OUT_MD.read_text(encoding="utf-8")
    assert "/home/" not in raw_text and "/run/media/" not in raw_text
    assert "/home/" not in md_text and "/run/media/" not in md_text

    _audit(json.loads(raw_text))


def _audit(report):
    from itertools import permutations
    from jepa_play.navigator import key
    from tools.ro02_probe.probe import PAIRS
    from tools.ro02_probe.rows import DEMONYMS

    cfg = report["config"]
    assert (cfg["nav_seed"], cfg["visual_seed"], cfg["evidence_seed"]) == (23, 25, 31)
    assert (cfg["depth"], cfg["transition_tol"], cfg["n_local"], cfg["n_external"]) == (2, 0.1, 240, 330)
    align = report["alignment"]
    perm = align["inferred_perm"]
    assert sorted(perm) == list(range(4))
    local = [[*p.split(), adj] for p, adj in zip(PAIRS, DEMONYMS, strict=True)]
    atlas = json.loads((ROOT / "notes/results/atlas-facts.json").read_text())
    identities = set()
    truth = set()
    for suite, triples in (("local", local), ("external", atlas)):
        for i, triple in enumerate(triples):
            exemplar = local[(i + 1) % 40] if suite == "local" else local[0]
            for src, dst in permutations(range(3), 2):
                identities.add((suite, src, dst, triple[src], exemplar[dst], triple[dst]))
            for op, (src, dst) in enumerate(((0, 1), (1, 0), (0, 2), (2, 0))):
                truth.add((perm[op], key(triple[src]), key(triple[dst])))
    assert len(identities) == 570
    results = {}
    for mode in ("offline", "connected"):
        rows = report["cases"][mode]
        assert len(rows) == 570
        seen = set()
        counts = Counter()
        for idx, row in enumerate(rows):
            qid, suite, pair, outcome, calls, bi, nseg, ntile, ok, src, ex, expected, ans, facts = row
            seen.add((suite, *pair, src, ex, expected))
            assert qid == idx and nseg == ntile > 0 and calls >= 0
            assert outcome == ("abstain" if ans is None else "correct" if key(ans) == key(expected) else "wrong")
            assert nseg == len(facts) + int(ans is None)
            assert bi == any((a, key(k), key(v)) not in truth for a, k, v in facts)
            counts[suite, outcome] += 1
            counts[suite, "calls"] += calls
            counts["bad"] += bi
            counts["facts"] += len(facts)
            counts["visual"] += ok
            if suite == "external" and 0 not in pair:
                counts["two"] += 1
                counts["two_correct"] += outcome == "correct"
        assert seen == identities and counts["two"] == 110
        assert report["summary"][mode] == dict(
            local_total=240, local_correct=counts["local", "correct"],
            local_external_calls=counts["local", "calls"], external_total=330,
            external_correct=counts["external", "correct"], external_wrong=counts["external", "wrong"],
            external_abstain=counts["external", "abstain"], external_calls=counts["external", "calls"],
            external_two_hop_total=110, external_two_hop_correct=counts["two_correct"],
            facts_checked=counts["facts"], bad_intermediate=counts["bad"], visuals_all_ok=counts["visual"] == 570,
        )
        results[mode] = counts
    off, con = results["offline"], results["connected"]
    gates = dict(
        inferred_perm_matches=perm == align["evidence_perm"],
        local_240_both_zero_ext=all(c["local", "correct"] == 240 and not c["local", "calls"] for c in (off, con)),
        offline_330_abstain_zero_ext=off["external", "abstain"] == 330 and not off["external", "calls"],
        connected_ext_ge_245=con["external", "correct"] >= 245,
        connected_two_hop_ge_74=con["two_correct"] >= 74,
        zero_wrong_or_bad_intermediate=not any(c["bad"] or c["external", "wrong"] or c["local", "wrong"] for c in (off, con)),
        unique_ordered_visuals_both=off["visual"] == con["visual"] == 570,
    )
    gates["passed"] = all(gates.values())
    assert gates == report["gates"] and gates["passed"]


def test_wrong_first_step_despite_correct_final():
    from types import SimpleNamespace
    steps = [SimpleNamespace(action=3, key="Paris", returned="Germany"),
             SimpleNamespace(action=1, key="France", returned="French")]
    truth = bm._build_true_edges([["France", "Paris", "French"]])
    facts, bad = bm._audit_segments(steps, {3: 1, 1: 2}, truth)
    assert facts[-1][-1] == "French" and bad


@pytest.mark.parametrize("damage", ["duplicate", "omission", "below_threshold"])
def test_audit_rejects_stale_results(damage):
    report = json.loads(OUT_JSON.read_text())
    rows = report["cases"]["connected"]
    if damage == "duplicate":
        rows[1][1:] = rows[0][1:]
    elif damage == "omission":
        rows.pop()
    else:
        row = next(r for r in rows if r[1] == "external" and r[3] == "correct" and r[6] == 1)
        row[3], row[12], row[13] = "abstain", None, []
        report["summary"]["connected"].update(external_correct=244, external_abstain=86, facts_checked=650)
    with pytest.raises(AssertionError):
        _audit(report)
