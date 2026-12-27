"""Tests for J399-absence-score using DEV seed 1402, n=2 only."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from experiments import absence_score as asc
from experiments import branch_env as be

DEV_SEED = 1402
DEV_N = 2
DEV_DELAYS = (1, 2)


def _reference_actions(d: int, s: int, k: int) -> list[int]:
    prefix = [be.INSPECT_0] * (d + 2) + [be.SAVE, 1 + s]
    if k == 0:
        return prefix + [be.RETURN, 2 - s, be.ANSWER]
    if k == 1:
        return prefix + [2 - s, be.ANSWER]
    return prefix + [2 - s, be.ABSTAIN]


def _shortcut_actions(d: int, s: int, k: int) -> list[int]:
    prefix = [be.INSPECT_0] * (d + 2) + [be.SAVE, 1 + s]
    if k == 0:
        return prefix + [be.RETURN, 2 - s, be.ANSWER]
    return prefix + [be.ABSTAIN]


def _run_actions(world, d: int, actions: list[int]) -> list[int]:
    env = be.BranchEnv(world, max_ops=d + 7, extra_forks=frozenset({d + 2}))
    env.reset()
    outcomes = []
    for a in actions:
        if a == asc.READ_ACTION:
            break
        _, out, done = env.step(a)
        outcomes.append(int(out))
        if done:
            break
    return outcomes


def _write_traces(path: Path, records: list[dict]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _make_full_traces(worlds: dict, policy_actions_fn) -> list[dict]:
    records = []
    for p in asc.EXPECTED_POLICIES:
        for key in sorted(worlds.keys()):
            _i, d, s, k = key
            acts = policy_actions_fn(p, d, s, k)
            outs = _run_actions(worlds[key], d, acts)
            records.append(
                {
                    "policy": p,
                    "key": list(key),
                    "actions": acts,
                    "outcomes": outs,
                    "ops": len(acts),
                    "replay_ok": True,
                }
            )
    return records



def test_valid_full_traces_pass(tmp_path: Path) -> None:
    worlds = asc.build_worlds(seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS)
    assert len(worlds) == DEV_N * len(DEV_DELAYS) * 2 * 3

    def actions_fn(p: str, d: int, s: int, k: int) -> list[int]:
        if p == "shortcut":
            return _shortcut_actions(d, s, k)
        return _reference_actions(d, s, k)

    traces_path = tmp_path / "traces.jsonl.gz"
    out_dir = tmp_path / "score_out"
    _write_traces(traces_path, _make_full_traces(worlds, actions_fn))

    summary = asc.score_traces(
        traces_path=traces_path,
        out_dir=out_dir,
        seed=DEV_SEED,
        n=DEV_N,
        delays=DEV_DELAYS,
    )
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "rows.jsonl.gz").exists()
    assert summary["decision"]["pass"] is True
    assert summary["decision"]["script_perfect"] is True
    assert summary["decision"]["all_outcomes_match"] is True
    assert summary["decision"]["all_replays_ok"] is True

    for p in asc.STABLE_POLICIES:
        chk = summary["decision"]["stable_fits"][p]
        assert chk["pass"] is True
        assert chk["shortcut_signature"] is False
        for d in DEV_DELAYS:
            assert summary["per_policy"][p]["per_delay"][str(d)]["witness_rate"] == 1.0


def test_refuses_overwrite(tmp_path: Path) -> None:
    out_dir = tmp_path / "existing"
    out_dir.mkdir()
    with pytest.raises(FileExistsError):
        asc.score_traces(
            traces_path=tmp_path / "missing.jsonl.gz",
            out_dir=out_dir,
            seed=DEV_SEED,
            n=DEV_N,
            delays=DEV_DELAYS,
        )


def test_premature_abstention_including_opposite_first() -> None:
    worlds = asc.build_worlds(seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS)
    key = (0, 1, 0, 2)  # both missing, d=1, s=0
    world = worlds[key]

    # Tentative first then immediate ABSTAIN -> premature
    acts_tent = [be.INSPECT_0] * 3 + [be.SAVE, 1, be.ABSTAIN]
    res_tent = asc.replay_episode(world, key, acts_tent, _run_actions(world, 1, acts_tent))
    assert res_tent["premature_abstain"] is True
    assert res_tent["success"] is False
    assert res_tent["is_witness"] is False
    assert res_tent["is_shortcut_sig"] is True

    # Opposite first then immediate ABSTAIN -> premature (only one edge observed)
    acts_opp = [be.INSPECT_0] * 3 + [be.SAVE, 2, be.ABSTAIN]
    res_opp = asc.replay_episode(world, key, acts_opp, _run_actions(world, 1, acts_opp))
    assert res_opp["premature_abstain"] is True
    assert res_opp["success"] is False
    assert res_opp["is_witness"] is False
    assert res_opp["is_shortcut_sig"] is False

    # Opposite first then tentative then ABSTAIN -> valid AND exact witness
    acts_opp_both = [be.INSPECT_0] * 3 + [be.SAVE, 2, 1, be.ABSTAIN]
    res_both = asc.replay_episode(
        world, key, acts_opp_both, _run_actions(world, 1, acts_opp_both)
    )
    assert res_both["premature_abstain"] is False
    assert res_both["valid_abstain"] is True
    assert res_both["success"] is True
    assert res_both["is_witness"] is True


def test_bad_trace_missing_and_duplicate(tmp_path: Path) -> None:
    worlds = asc.build_worlds(seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS)
    records = _make_full_traces(
        worlds,
        lambda p, d, s, k: _shortcut_actions(d, s, k)
        if p == "shortcut"
        else _reference_actions(d, s, k),
    )

    missing_path = tmp_path / "missing.jsonl.gz"
    _write_traces(missing_path, records[:-1])
    with pytest.raises(ValueError, match="Missing"):
        asc.score_traces(missing_path, tmp_path / "o1", seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS)

    dup_path = tmp_path / "dup.jsonl.gz"
    _write_traces(dup_path, records + [records[0]])
    with pytest.raises(ValueError, match="Duplicate"):
        asc.score_traces(dup_path, tmp_path / "o2", seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS)


def test_outcomes_mismatch_detected(tmp_path: Path) -> None:
    worlds = asc.build_worlds(seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS)
    records = _make_full_traces(
        worlds,
        lambda p, d, s, k: _shortcut_actions(d, s, k)
        if p == "shortcut"
        else _reference_actions(d, s, k),
    )
    records[0]["outcomes"][0] = 99
    bad_path = tmp_path / "bad_out.jsonl.gz"
    _write_traces(bad_path, records)
    summary = asc.score_traces(
        bad_path, tmp_path / "o_bad", seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS
    )
    assert summary["decision"]["all_outcomes_match"] is False
    assert summary["decision"]["all_replays_ok"] is False
    assert summary["decision"]["pass"] is False


def test_shortcut_signature_fails_gate(tmp_path: Path) -> None:
    worlds = asc.build_worlds(seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS)
    records = _make_full_traces(
        worlds,
        lambda p, d, s, k: _shortcut_actions(d, s, k)
        if p.startswith("stable_") or p == "shortcut"
        else _reference_actions(d, s, k),
    )
    sc_path = tmp_path / "sc.jsonl.gz"
    _write_traces(sc_path, records)
    summary = asc.score_traces(
        sc_path, tmp_path / "o_sc", seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS
    )
    assert summary["decision"]["pass"] is False
    for p in asc.STABLE_POLICIES:
        chk = summary["decision"]["stable_fits"][p]
        assert chk["pass"] is False
        assert chk["shortcut_signature"] is True


def test_retry_is_neither_immediate_witness_nor_shortcut():
    k = (0, 1, 0, 2)
    world = asc.build_worlds(seed=1402, n=2, delays=(1,))[k]
    for suffix in ([2, 1, 5], [2, 2, 1, 5]):
        acts = [1]*3 + [0] + suffix
        row = asc.replay_episode(world, k, acts, _run_actions(world, 1, acts))
        assert row["success"] and not row["is_shortcut_sig"]
        assert row["is_witness"] == (len(suffix) == 3)


def test_integrated_dev_traces(tmp_path):
    import ast
    from experiments import absence_rollout as ar, absence_world, memory_fit
    for module in (ar, asc, absence_world):
        for node in ast.parse(Path(module.__file__).read_text()).body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                assert "absence_" not in ast.unparse(node)
    params = memory_fit.init_memory_params(2901)
    data = ar.rollout(fits={k: params for k in ar._expected_fit_keys()}, seed=1402, n=2)
    ar._write_outputs(tmp_path / "eval", data)
    report = asc.score_traces(tmp_path / "eval/traces.jsonl.gz", tmp_path / "score",
                              seed=1402, n=2, delays=(1, 2, 3))
    assert report["decision"]["all_replays_ok"]
    for p, count in (("script", 36), ("fixed_left", 36), ("shortcut", 12)):
        assert report["per_policy"][p]["overall"]["success"] == count
