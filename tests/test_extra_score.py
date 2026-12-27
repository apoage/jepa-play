"""DEV unit tests for experiments.extra_score (J451)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence, Tuple

import pytest

from experiments import composed_run
from experiments import composed_score
from experiments import extra_score
from experiments.branch_env import ABSTAIN, INSPECT_0
from experiments.memory_world import MemoryEnv

DEV_SEED = 1402
DEV_N = 1
DEV_DELAYS = (1,)
DEV_POLICIES = ("rotated_2901",)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def _make_grid(
    *,
    seed: int,
    n: int,
    delays: Sequence[int],
    extra_budget: int,
    actions_fn: Callable[[Tuple[int, int, int, str], Any], List[int]],
    policies: Sequence[str] = DEV_POLICIES,
) -> List[Dict[str, Any]]:
    cases = extra_score.build_cases(seed, n, delays, extra_budget=extra_budget)
    rows: List[Dict[str, Any]] = []
    for policy in policies:
        for key, world in sorted(cases.items()):
            env = MemoryEnv(world)
            env.reset()
            planned = actions_fn(key, world)
            executed: List[int] = []
            outcomes: List[int] = []
            for a in planned:
                _, outcome, done = env.step(a)
                executed.append(int(a))
                outcomes.append(int(outcome))
                if done:
                    break
            rows.append(
                composed_run._make_row(
                    policy=policy,
                    variant="feedback",
                    key=key,
                    actions=executed,
                    outcomes=outcomes,
                    env=env,
                )
            )
    return rows


def test_score_recovery_and_forced_control(tmp_path: Path) -> None:
    def base_actions(key: Tuple[int, int, int, str], world: Any) -> List[int]:
        _, d, s, mode = key
        if mode == "clean":
            return composed_score.expected_sequence(d, s, mode)
        # Conflict: exact prefix then pad with INSPECT_0 until timeout.
        prefix = composed_score.expected_sequence(d, s, mode)[:-1]
        return prefix + [INSPECT_0] * (world.budget - len(prefix))

    def extra_actions(key: Tuple[int, int, int, str], world: Any) -> List[int]:
        _, d, s, mode = key
        if mode == "clean":
            return composed_score.expected_sequence(d, s, mode)
        # Conflict: same base timeout prefix, then autonomous ABSTAIN at +1.
        b_acts = base_actions(key, type("W", (), {"budget": world.budget - 4})())
        return b_acts + [ABSTAIN]

    base_path = tmp_path / "base.jsonl"
    extra_path = tmp_path / "extra.jsonl"
    _write_jsonl(
        base_path,
        _make_grid(
            seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS, extra_budget=0, actions_fn=base_actions
        ),
    )
    _write_jsonl(
        extra_path,
        _make_grid(
            seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS, extra_budget=4, actions_fn=extra_actions
        ),
    )

    report = extra_score.score_grids(
        base_path,
        extra_path,
        seed=DEV_SEED,
        n=DEV_N,
        delays=DEV_DELAYS,
        expected_policies=DEV_POLICIES,
    )
    pol = report["policies"]["rotated_2901"]
    clean = pol["modes"]["clean"]
    conflict = pol["modes"]["conflict"]

    assert clean["base"]["success_rate"] == 1.0
    assert clean["extra"]["success_rate"] == 1.0
    assert clean["extra"]["extra_actions"] == 0
    assert clean["extra"]["unsupported"] == 0

    assert conflict["base"]["timeout"] == conflict["base"]["n"]
    assert conflict["extra"]["success_rate"] == 1.0
    assert conflict["extra"]["extra_actions"] == conflict["base"]["n"]
    assert conflict["recovery"]["rate"] == 1.0
    assert conflict["recovery"]["inconclusive"] is False
    assert conflict["forced_abstain_control"]["success_rate"] == 1.0
    assert conflict["forced_abstain_control"]["extra_actions"] == conflict["base"]["n"]
    assert pol["decision"]["pass"] is True


def test_empty_recovery_is_inconclusive(tmp_path: Path) -> None:
    def exact(key: Tuple[int, int, int, str], _world: Any) -> List[int]:
        _, d, s, mode = key
        return composed_score.expected_sequence(d, s, mode)

    base_path = tmp_path / "base.jsonl"
    extra_path = tmp_path / "extra.jsonl"
    _write_jsonl(
        base_path,
        _make_grid(seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS, extra_budget=0, actions_fn=exact),
    )
    _write_jsonl(
        extra_path,
        _make_grid(seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS, extra_budget=4, actions_fn=exact),
    )

    report = extra_score.score_grids(
        base_path,
        extra_path,
        seed=DEV_SEED,
        n=DEV_N,
        delays=DEV_DELAYS,
        expected_policies=DEV_POLICIES,
    )
    pol = report["policies"]["rotated_2901"]
    assert pol["modes"]["conflict"]["recovery"]["denominator"] == 0
    assert pol["modes"]["conflict"]["recovery"]["inconclusive"] is True
    assert pol["decision"]["recovery_ge_75"] is None
    assert pol["decision"]["pass"] is None


def test_rejects_tampered_row(tmp_path: Path) -> None:
    def exact(key: Tuple[int, int, int, str], _world: Any) -> List[int]:
        _, d, s, mode = key
        return composed_score.expected_sequence(d, s, mode)

    rows = _make_grid(seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS, extra_budget=0, actions_fn=exact)
    bad_rows = [dict(r) for r in rows]
    bad_rows[0]["at_goal"] = not bad_rows[0]["at_goal"]

    base_path = tmp_path / "base.jsonl"
    extra_path = tmp_path / "extra.jsonl"
    _write_jsonl(base_path, bad_rows)
    _write_jsonl(
        extra_path,
        _make_grid(seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS, extra_budget=4, actions_fn=exact),
    )

    with pytest.raises(ValueError, match="mismatch"):
        extra_score.score_grids(
            base_path,
            extra_path,
            seed=DEV_SEED,
            n=DEV_N,
            delays=DEV_DELAYS,
            expected_policies=DEV_POLICIES,
        )


def test_rejects_bad_prefix_between_base_and_extra(tmp_path: Path) -> None:
    def base_timeout(key: Tuple[int, int, int, str], world: Any) -> List[int]:
        _, d, s, mode = key
        if mode == "clean":
            return composed_score.expected_sequence(d, s, mode)
        prefix = composed_score.expected_sequence(d, s, mode)[:-1]
        return prefix + [INSPECT_0] * (world.budget - len(prefix))

    def extra_diverged(key: Tuple[int, int, int, str], world: Any) -> List[int]:
        _, d, s, mode = key
        if mode == "clean":
            return composed_score.expected_sequence(d, s, mode)
        # Diverges on the last base action (ABSTAIN instead of INSPECT_0).
        return composed_score.expected_sequence(d, s, mode)

    base_path = tmp_path / "base.jsonl"
    extra_path = tmp_path / "extra.jsonl"
    _write_jsonl(
        base_path,
        _make_grid(
            seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS, extra_budget=0, actions_fn=base_timeout
        ),
    )
    _write_jsonl(
        extra_path,
        _make_grid(
            seed=DEV_SEED, n=DEV_N, delays=DEV_DELAYS, extra_budget=4, actions_fn=extra_diverged
        ),
    )

    with pytest.raises(ValueError, match="not a prefix"):
        extra_score.score_grids(
            base_path,
            extra_path,
            seed=DEV_SEED,
            n=DEV_N,
            delays=DEV_DELAYS,
            expected_policies=DEV_POLICIES,
        )


def test_cli_refuses_overwrite(tmp_path: Path) -> None:
    out_path = tmp_path / "out.json"
    out_path.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        extra_score.main(
            [
                "--base",
                str(tmp_path / "base.jsonl"),
                "--extra",
                str(tmp_path / "extra.jsonl"),
                "--out",
                str(out_path),
                "--held-out",
            ]
        )
