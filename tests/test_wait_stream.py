"""DEV tests for experiments.wait_stream (J484)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Tuple

import jax
import jax.numpy as jnp
import pytest

from experiments import branch_env, memory_fit, revisit_world, wait_stream


def _fake_step_fn(params: Any, packed_obs: jax.Array, state: jax.Array) -> Any:
    """Deterministic step function that returns ABSTAIN on step 0."""
    from types import SimpleNamespace

    latent = jnp.zeros((wait_stream.LATENT_DIM,), dtype=jnp.float32)
    return SimpleNamespace(
        action=jnp.asarray(branch_env.ABSTAIN, dtype=jnp.int32),
        state=state,
        segment_latent=latent,
    )


def _write_natural_jsonl(
    root: Path,
    policies: dict[str, Any],
    cases: List[Tuple[Tuple[int, int, int, str], Any]],
    actions: List[int],
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "natural.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for policy_name in sorted(policies.keys()):
            for key, _world in cases:
                row = {
                    "policy": policy_name,
                    "variant": wait_stream.MODEL_VARIANT,
                    "key": list(key),
                    "actions": list(actions),
                }
                fh.write(json.dumps(row) + "\n")
    return path


def test_run_stream_dev_fidelity_and_json_safe(tmp_path: Path) -> None:
    params = memory_fit.init_memory_params(1402)
    policies = {"rotated_2901": params}
    dev_cases = list(revisit_world.cases(1402, 1, (1,)))
    assert len(dev_cases) > 0

    _write_natural_jsonl(tmp_path, policies, dev_cases, [branch_env.ABSTAIN])

    report = wait_stream.run_stream(
        policies,
        tmp_path,
        seed=1402,
        n=1,
        delays=(1,),
        cases_fn=lambda seed, n, delays: dev_cases,
        step_fn=_fake_step_fn,
    )

    # Must be JSON-safe.
    roundtrip = json.loads(json.dumps(report))
    assert roundtrip["experiment_id"] == "J484-wait-stream"
    assert roundtrip["all_ok"] is True
    assert roundtrip["trace_fidelity"] == 1.0
    assert roundtrip["segment_fidelity"] == 1.0
    assert roundtrip["total_episodes"] == len(dev_cases)
    assert roundtrip["passed_episodes"] == len(dev_cases)
    assert roundtrip["failed_episodes"] == 0
    assert roundtrip["total_segments"] == len(dev_cases)
    assert roundtrip["total_tiles"] == len(dev_cases)
    assert roundtrip["text_elapsed_s_total"] >= 0.0
    assert roundtrip["drain_elapsed_s_total"] >= 0.0

    for ep in report["episodes"]:
        assert ep["stream_ok"] is True
        assert ep["actions"] == [branch_env.ABSTAIN]
        assert ep["saved_actions"] == [branch_env.ABSTAIN]
        assert ep["tiles"] == 1
        assert ep["segments"] == 1
        assert ep["text_s"] >= 0.0
        assert ep["drain_s"] >= 0.0
        assert ep["digests"][0]["query_id"] == ep["query_id"]
        assert ep["digests"][0]["segment_index"] == 0
        assert isinstance(ep["digests"][0]["digest"], str) and ep["digests"][0]["digest"]


def test_run_stream_detects_saved_mismatch(tmp_path: Path) -> None:
    params = memory_fit.init_memory_params(1402)
    policies = {"rotated_2901": params}
    dev_cases = list(revisit_world.cases(1402, 1, (1,)))[:1]

    _write_natural_jsonl(tmp_path, policies, dev_cases, [branch_env.ANSWER])

    report = wait_stream.run_stream(
        policies,
        tmp_path,
        seed=1402,
        n=1,
        delays=(1,),
        cases_fn=lambda seed, n, delays: dev_cases,
        step_fn=_fake_step_fn,
    )

    assert report["all_ok"] is False
    assert report["trace_fidelity"] == 0.0
    assert report["segment_fidelity"] == 1.0
    assert report["failed_episodes"] == 1
    assert report["episodes"][0]["saved_actions_match"] is False
    assert report["episodes"][0]["actions_match"] is True


def test_run_stream_missing_saved_raises(tmp_path: Path) -> None:
    params = memory_fit.init_memory_params(1402)
    policies = {"rotated_2901": params}
    dev_cases = list(revisit_world.cases(1402, 1, (1,)))[:1]

    _write_natural_jsonl(tmp_path, policies, [], [])

    with pytest.raises(ValueError, match="Missing saved natural.jsonl actions"):
        wait_stream.run_stream(
            policies,
            tmp_path,
            seed=1402,
            n=1,
            delays=(1,),
            cases_fn=lambda seed, n, delays: dev_cases,
            step_fn=_fake_step_fn,
        )
