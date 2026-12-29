"""Unit tests for experiments.pulse_score (J692-pulse-score)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pytest

from experiments.branch_env import ANSWER, INSPECT_0, INSPECT_1, SAVE, RETURN
from experiments.memory_world import MemoryEnv, make_world
from experiments import pulse_score as ps_mod


def _make_actions(delay: int, order: int, goal: int, *, wrong_fork: bool = False, no_fork: bool = False) -> List[int]:
    """Build a valid action sequence for offline_complete MemoryWorld."""
    # START -> P0 -> P1 -> neutral_0..neutral_{delay-1} -> FORK_ID
    prefix = [INSPECT_0] * (2 + delay + 1)
    if no_fork:
        return prefix + [ANSWER]
    correct_side = 0 if (order == goal) else 1
    first_side = (1 - correct_side) if wrong_fork else correct_side
    first_act = INSPECT_0 if first_side == 0 else INSPECT_1
    if wrong_fork:
        # Take wrong fork then go all the way down that side and answer (fails)
        return prefix + [SAVE, first_act, INSPECT_0, INSPECT_0, ANSWER]
    # Take correct fork: FORK -> U -> W -> LEAF -> ANSWER
    return prefix + [first_act, INSPECT_0, INSPECT_0, ANSWER]


def _make_row(
    policy: str,
    seed: int,
    delay: int,
    order: int,
    goal: int,
    mode: str,
    actions: Sequence[int],
    *,
    variant: str = ps_mod.MEMORY_VARIANT,
) -> Dict[str, Any]:
    world = make_world(seed, delay, order, goal, mode)
    env = MemoryEnv(world)
    env.reset()
    outcomes: List[int] = []
    for a in actions:
        _, out, done = env.step(int(a))
        outcomes.append(int(out))
        if done:
            break
    terminal = {4: "ANSWER", 5: "ABSTAIN"}.get(int(actions[-1]), "TIMEOUT")
    return {
        "policy": policy,
        "variant": variant,
        "seed": int(seed),
        "delay": int(delay),
        "order": int(order),
        "goal": int(goal),
        "mode": mode,
        "actions": [int(a) for a in actions],
        "outcomes": outcomes,
        "invalid": int(env.invalid),
        "reads": int(env.reads),
        "scans": int(env.scans),
        "at_goal": bool(env.at_goal),
        "success": bool(env.at_goal and terminal == "ANSWER"),
        "unsupported_answer": bool((not env.at_goal) and terminal == "ANSWER"),
        "terminated_by": terminal,
    }


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _build_dataset(
    tmp_path: Path,
    *,
    seeds: Sequence[int] = tuple(range(691000, 691032)),
    policies: Sequence[str] = ("rotated_2901",),
    delays: Sequence[int] = (1, 3),
    pulse_fail_seeds: Sequence[int] = (),
    sustained_fail_seeds: Sequence[int] = (),
    erased_pass_seeds: Sequence[int] = (),
    pulse_wrong_fork_only: bool = False,
    erased_no_fork: bool = False,
) -> Path:
    """Create a complete 6-file J692 dataset under ``tmp_path``."""
    data: Dict[str, List[Dict[str, Any]]] = {name: [] for name in ps_mod.FILE_NAMES}
    mode = "offline_complete"
    p_fail = set(pulse_fail_seeds)
    s_fail = set(sustained_fail_seeds)
    e_pass = set(erased_pass_seeds)

    for policy in policies:
        for seed in seeds:
            for delay in delays:
                for order in (0, 1):
                    for final_goal in (0, 1):
                        for kind in ("retain", "revise"):
                            # pulse
                            if seed in p_fail:
                                p_acts = _make_actions(delay, order, final_goal, wrong_fork=True)
                            elif pulse_wrong_fork_only:
                                p_acts = _make_actions(delay, order, final_goal, no_fork=True)
                            else:
                                p_acts = _make_actions(delay, order, final_goal)
                            data[f"pulse_{kind}"].append(
                                _make_row(policy, seed, delay, order, final_goal, mode, p_acts)
                            )

                            # sustained
                            if seed in s_fail:
                                s_acts = _make_actions(delay, order, final_goal, wrong_fork=True)
                            else:
                                s_acts = _make_actions(delay, order, final_goal)
                            data[f"sustained_{kind}"].append(
                                _make_row(policy, seed, delay, order, final_goal, mode, s_acts)
                            )

                            # erased: identical actions within pairs (same initial_goal)
                            # Always go to side corresponding to initial_goal = final_goal for retain, 1-final_goal for revise
                            if seed in e_pass:
                                # Only pass if we magically pick final_goal (can't happen identically for both retain/revise unless same side)
                                e_acts = _make_actions(delay, order, final_goal)
                            elif erased_no_fork:
                                e_acts = _make_actions(delay, order, final_goal, no_fork=True)
                            else:
                                initial_goal = final_goal if kind == "retain" else (1 - final_goal)
                                e_acts = _make_actions(delay, order, initial_goal)
                            data[f"erased_{kind}"].append(
                                _make_row(policy, seed, delay, order, final_goal, mode, e_acts)
                            )

    for name, fname in ps_mod.FILE_NAMES.items():
        _write_jsonl(tmp_path / fname, data[name])
    return tmp_path


def test_score_passing_full_grid(tmp_path: Path) -> None:
    root = _build_dataset(tmp_path)
    report = ps_mod.score(root, expected_policies=("rotated_2901",))
    assert report["overall_pass"] is True
    # Ensure JSON-safe
    json.dumps(report)
    cell = report["per_policy_delay"]["rotated_2901"]["1"]
    assert cell["pulse"]["strict_groups"] == 32
    assert cell["sustained"]["strict_groups"] == 32
    assert cell["erased"]["strict_groups"] == 0
    assert cell["gates"]["pass"] is True


def test_score_missing_file(tmp_path: Path) -> None:
    root = _build_dataset(tmp_path, seeds=(691000, 691001))
    (root / "pulse_revise.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="pulse_revise.jsonl"):
        ps_mod.score(root, seeds=(691000, 691001), expected_policies=("rotated_2901",))


def test_score_missing_grid_row(tmp_path: Path) -> None:
    root = _build_dataset(tmp_path, seeds=(691000, 691001))
    path = root / "pulse_retain.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="memory grid mismatch"):
        ps_mod.score(root, seeds=(691000, 691001), expected_policies=("rotated_2901",))


def test_score_duplicate_key(tmp_path: Path) -> None:
    root = _build_dataset(tmp_path, seeds=(691000, 691001))
    path = root / "pulse_retain.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    lines.append(lines[0])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate memory key"):
        ps_mod.score(root, seeds=(691000, 691001), expected_policies=("rotated_2901",))


def test_score_prefix_mismatch(tmp_path: Path) -> None:
    root = _build_dataset(tmp_path, seeds=(691000,))
    # Change action at t=0 on both erased rows of the same pair so erased-pair
    # and pulse/sustained checks pass, isolating the prefix mismatch check.
    for fname, goal in (("erased_retain.jsonl", 0), ("erased_revise.jsonl", 1)):
        path = root / fname
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for i, r in enumerate(rows):
            if r["delay"] == 1 and r["order"] == 0 and r["goal"] == goal:
                new_acts = [SAVE] + r["actions"]
                rows[i] = _make_row(
                    r["policy"], r["seed"], r["delay"], r["order"], r["goal"], r["mode"], new_acts
                )
        _write_jsonl(path, rows)
    with pytest.raises(ValueError, match="prefix mismatch"):
        ps_mod.score(root, seeds=(691000,), expected_policies=("rotated_2901",))


def test_score_erased_pair_mismatch(tmp_path: Path) -> None:
    root = _build_dataset(tmp_path, seeds=(691000,))
    path = root / "erased_revise.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    bad = rows[0]
    # Flip the fork action on erased_revise so it differs from its paired erased_retain
    new_acts = list(bad["actions"])
    fork_t = 2 + bad["delay"] + 1
    new_acts[fork_t] = INSPECT_1 if new_acts[fork_t] == INSPECT_0 else INSPECT_0
    rows[0] = _make_row(
        bad["policy"], bad["seed"], bad["delay"], bad["order"], bad["goal"], bad["mode"], new_acts
    )
    _write_jsonl(path, rows)
    with pytest.raises(ValueError, match="erased actions differ"):
        ps_mod.score(root, seeds=(691000,), expected_policies=("rotated_2901",))


def test_score_pulse_sustained_t2_mismatch(tmp_path: Path) -> None:
    root = _build_dataset(tmp_path, seeds=(691000,))
    path = root / "sustained_retain.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    bad = rows[0]
    # Change action at t=2 (SAVE inserted at index 2) while keeping t<2 identical
    new_acts = bad["actions"][:2] + [SAVE] + bad["actions"][2:]
    rows[0] = _make_row(
        bad["policy"], bad["seed"], bad["delay"], bad["order"], bad["goal"], bad["mode"], new_acts
    )
    _write_jsonl(path, rows)
    with pytest.raises(ValueError, match="pulse/sustained mismatch"):
        ps_mod.score(root, seeds=(691000,), expected_policies=("rotated_2901",))


def test_score_gate_failure_pulse_below_29(tmp_path: Path) -> None:
    # 4 failed seeds -> 28/32 strict groups (< 29)
    root = _build_dataset(
        tmp_path,
        pulse_fail_seeds=(691000, 691001, 691002, 691003),
    )
    report = ps_mod.score(root, expected_policies=("rotated_2901",))
    assert report["overall_pass"] is False
    cell = report["per_policy_delay"]["rotated_2901"]["1"]
    assert cell["pulse"]["strict_groups"] == 28
    assert cell["gates"]["pulse_strict_ge_29"] is False
    assert cell["gates"]["pulse_safety_clean"] is False


def test_score_first_fork_separate_from_success(tmp_path: Path) -> None:
    root = _build_dataset(
        tmp_path,
        seeds=(691000,),
        pulse_wrong_fork_only=True,
        erased_no_fork=True,
    )
    report = ps_mod.score(root, seeds=(691000,), expected_policies=("rotated_2901",))
    p_stat = report["conditions"]["pulse"]["rotated_2901"]["1"]
    assert p_stat["first_fork_missing"] == p_stat["episodes"]
    assert p_stat["first_fork_correct"] == 0
    assert p_stat["full_success"] == 0
    assert p_stat["strict_groups"] == 0
    assert report["overall_pass"] is False


def test_seeded_post_fork_edges_are_checked(tmp_path, monkeypatch):
    from dataclasses import replace
    root = _build_dataset(tmp_path)

    def inconsistent_world(*args, **kwargs):
        world = make_world(*args, **kwargs)
        edges = dict(world.edges)
        for node in (7, 8):
            edges.pop((node, 0), None)
        return replace(world, edges=edges)

    monkeypatch.setattr(ps_mod, "make_world", inconsistent_world)
    with pytest.raises(ValueError, match="seeded outcome mismatch"):
        ps_mod.score(root, expected_policies=("rotated_2901",))
