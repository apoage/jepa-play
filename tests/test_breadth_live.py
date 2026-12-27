"""CPU mock tests for experiments.breadth_live (J679-breadth-live)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import jax.numpy as jnp
import pytest

from experiments import breadth_live as bl
from experiments import compact_live as cl


def _make_fake_ps(fail_map: Dict[str, int] | None = None) -> SimpleNamespace:
    """Return a fake persistence_score module supporting score_memory_rows."""
    fail_map = fail_map or {}

    def score_memory_rows(
        rows,
        *,
        expected_policies,
        seeds,
        delays,
        orders,
        goals,
        modes,
        variant,
        replay_fn=None,
    ):
        policies: Dict[str, Any] = {}
        episodes: Dict[Tuple[Any, ...], bool] = {}
        for pol in expected_policies:
            p_rows = [r for r in rows if r["policy"] == pol]
            by_mode: Dict[str, Any] = {}
            total_ok = 0
            total_n = 0
            for m in modes:
                m_rows = [r for r in p_rows if r["mode"] == m]
                ok = sum(1 for r in m_rows if r["success"])
                by_mode[m] = {
                    "count": len(m_rows),
                    "success": ok,
                    "success_rate": ok / len(m_rows) if m_rows else 0.0,
                }
                total_ok += ok
                total_n += len(m_rows)
            policies[pol] = {
                "overall": {
                    "count": total_n,
                    "success": total_ok,
                    "success_rate": total_ok / total_n if total_n else 0.0,
                    "invalid": sum(int(r.get("invalid", 0)) for r in p_rows),
                    "timeouts": sum(
                        1 for r in p_rows if r.get("terminated_by") == "TIMEOUT"
                    ),
                    "unsupported": sum(
                        1 for r in p_rows if r.get("unsupported_answer", False)
                    ),
                },
                "by_mode": by_mode,
                "complete_reads": sum(int(r.get("complete_reads", 0)) for r in p_rows),
            }
            for r in p_rows:
                ep_key = (
                    r["policy"],
                    int(r["seed"]),
                    int(r["delay"]),
                    int(r["order"]),
                    int(r["goal"]),
                    r["mode"],
                )
                episodes[ep_key] = bool(r["success"])
        return {"policies": policies, "episodes": episodes}

    return SimpleNamespace(
        MEMORY_MODES=("clean", "noise"),
        score_memory_rows=score_memory_rows,
    )


def _write_rows(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )


def test_constants_and_schedule():
    assert bl.EVAL_SEEDS == tuple(range(679000, 679016))
    assert bl.SOURCES == ("j598", "narrow", "wide")
    assert len(bl.SCHEDULE) == 10
    keys = [k for k, *_ in bl.SCHEDULE]
    assert keys == [
        "j598_early",
        "j598_late",
        "j598_never",
        "narrow_early",
        "narrow_late",
        "narrow_never",
        "wide_early",
        "wide_late",
        "wide_never",
        "wide_erased",
    ]


def test_run_eval_loads_correct_models_per_arm_and_respects_seeds_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    load_calls: List[Tuple[str, str, str]] = []
    episode_tags: List[Tuple[str, int]] = []

    fake_jgm = SimpleNamespace(
        make_step=lambda family, arm: f"step:{arm}",
        load_policy=lambda base, pred, fit, family, name: {
            "base": f"orig_base:{name}",
            "read_map": f"orig_rm:{name}",
            "tag": f"orig:{name}",
        },
    )

    def fake_load_trained(trained_dir, name, orig, *, full_state_size=145):
        assert full_state_size == (71 if Path(trained_dir).name in ("narrow", "wide") else 145)
        tdir = Path(trained_dir)
        load_calls.append((tdir.name, name, orig["tag"]))
        return {
            "base": orig["base"],
            "read_map": orig["read_map"],
            "tag": f"trained:{tdir.name}:{name}:{orig['tag']}",
        }

    fake_te = SimpleNamespace(load_trained_bundle=fake_load_trained)
    fake_pe = SimpleNamespace(
        load_checkpoint=lambda p: (
            {"w": jnp.ones((1,), dtype=jnp.float32)},
            {"w": jnp.ones((1,), dtype=jnp.float32)},
        )
    )
    fake_ll = SimpleNamespace(
        make_episode_encoder=lambda variant, delay: f"enc:{variant}:{delay}"
    )

    def fake_run_episode(**kwargs):
        tag = kwargs["params"]["tag"]
        episode_tags.append((tag, kwargs["seed"]))
        is_never = kwargs["encode_fn"].startswith("enc:never:")
        is_erased = kwargs["step_fn"] == "step:erased"
        return {
            "policy": kwargs["policy_name"],
            "seed": kwargs["seed"],
            "delay": kwargs["delay"],
            "order": kwargs["order"],
            "goal": kwargs["goal"],
            "mode": kwargs["mode"],
            "success": (not is_erased) and (not is_never),
            "invalid": 0,
            "reads": 0 if is_never else 1,
            "complete_reads": 0,
            "unsupported_answer": False,
            "terminated_by": "ABSTAIN" if is_never else "ANSWER",
            "actions": [5] if is_never else [1],
            "model_tag": tag,
        }

    fake_fe = SimpleNamespace(run_memory_episode=fake_run_episode)
    fake_mw = SimpleNamespace(MODES=("clean",))
    fake_ps = _make_fake_ps()

    monkeypatch.setattr(cl, "_get_joint_goal_memory", lambda: fake_jgm)
    monkeypatch.setattr(cl, "_get_timing_eval", lambda: fake_te)
    monkeypatch.setattr(cl, "_get_predictive_eval", lambda: fake_pe)
    monkeypatch.setattr(cl, "_get_late_live", lambda: fake_ll)
    monkeypatch.setattr(cl, "_get_feedback_eval", lambda: fake_fe)
    monkeypatch.setattr(cl, "_get_memory_world", lambda: fake_mw)
    monkeypatch.setattr(cl, "_get_persistence_score", lambda: fake_ps)
    monkeypatch.setattr(
        cl,
        "swap_predictor_bundle",
        lambda orig, params, target, name, expected_h0_size: {
            "base": orig["base"],
            "read_map": orig["read_map"],
            "tag": f"aug:{name}",
        },
    )

    out_dir = tmp_path / "out"
    res = bl.run_eval(
        tmp_path / "base",
        tmp_path / "pred",
        tmp_path / "fit",
        tmp_path / "j641",
        tmp_path / "j674",
        tmp_path / "breadth",
        out_dir=out_dir,
        expected_names=("rotated_2901",),
        seeds=(11,),
        delays=(1,),
        orders=(0,),
        goals=(0,),
        modes=("clean",),
    )

    assert load_calls == [
        ("j641", "rotated_2901", "orig:rotated_2901"),
        ("narrow", "rotated_2901", "aug:rotated_2901"),
        ("wide", "rotated_2901", "aug:rotated_2901"),
    ]
    assert (out_dir / "scores.json").exists()
    assert res["counts"] == {k: 1 for k in bl.FILE_NAMES}

    j598_row = json.loads((out_dir / "j598_early.jsonl").read_text())
    narrow_row = json.loads((out_dir / "narrow_early.jsonl").read_text())
    wide_row = json.loads((out_dir / "wide_early.jsonl").read_text())
    assert "trained:j641:" in j598_row["model_tag"]
    assert "trained:narrow:" in narrow_row["model_tag"]
    assert "trained:wide:" in wide_row["model_tag"]
    assert all(s == 11 for _, s in episode_tags)


def test_score_failed_episode_comparison_and_breadth_gain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    fake_ps = _make_fake_ps()
    monkeypatch.setattr(cl, "_get_persistence_score", lambda: fake_ps)

    pol = "rotated_2901"
    seeds = (1, 2)
    delays = (1,)
    orders = (0,)
    goals = (0,)
    modes = ("clean",)

    def mk_rows(fail_seeds=(), is_never=False):
        out = []
        for s in seeds:
            ok = s not in fail_seeds
            out.append(
                {
                    "policy": pol,
                    "seed": s,
                    "delay": 1,
                    "order": 0,
                    "goal": 0,
                    "mode": "clean",
                    "success": ok and not is_never,
                    "invalid": 0,
                    "reads": 0 if is_never else 1,
                    "complete_reads": 0,
                    "unsupported_answer": False,
                    "terminated_by": "ABSTAIN" if is_never else "ANSWER",
                    "actions": [5] if is_never else [1],
                }
            )
        return out

    # j598: 0 fails, narrow: 1 early fail, wide: 0 fails, erased: 2 fails
    for key in bl.FILE_NAMES:
        if key.endswith("_never"):
            _write_rows(tmp_path / f"{key}.jsonl", mk_rows(is_never=True))
        elif key == "narrow_early":
            _write_rows(tmp_path / f"{key}.jsonl", mk_rows(fail_seeds=(1,)))
        elif key == "wide_erased":
            _write_rows(tmp_path / f"{key}.jsonl", mk_rows(fail_seeds=(1, 2)))
        else:
            _write_rows(tmp_path / f"{key}.jsonl", mk_rows())

    sc = bl.score(
        tmp_path,
        expected_policies=(pol,),
        seeds=seeds,
        delays=delays,
        orders=orders,
        goals=goals,
        modes=modes,
        min_strict_groups=1,
        min_group_gain_over_erased=1,
    )
    fe = sc["failed_episodes"][pol]
    assert fe["early"]["j598"] == 0
    assert fe["early"]["narrow"] == 1
    assert fe["early"]["wide"] == 0
    assert fe["early"]["wide_minus_narrow"] == -1
    assert fe["strictly_fewer_than_narrow"] is True
    assert fe["no_regression_vs_j598"] is True
    assert fe["breadth_gain"] is True
    assert sc["breadth_gain"] is True
    assert sc["overall_pass"] is True


def test_cli_accepts_breadth_flag():
    parser = bl._build_parser()
    args = parser.parse_args(
        [
            "--base",
            "b",
            "--predictive",
            "p",
            "--fit",
            "f",
            "--trained",
            "t",
            "--compact",
            "c",
            "--breadth",
            "br",
            "--out",
            "o",
        ]
    )
    assert args.breadth == Path("br")
    assert args.out == Path("o")
