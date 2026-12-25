"""J176: Diagnose projection arithmetic precision on untrained synthetic states.

Compares default vs explicit HIGHEST matmul precision for subspace projection
inside the J174-matched recurrent predictor rollout and in standalone roundtrips.
No training, no goal labels, no J175 rescoring, no global precision changes.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.identity_precision
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from experiments import subspace
from jepa_play import core

SEEDS = (1760, 1761, 1762)
N_INPUTS = 512
STATE_DIM = 64
HORIZON = 8
RANK4_DIM = 4

EYE_FAIL_MIN = 1e-4
MATCH_TOL = 1e-6
HIGHEST_ID_TOL = 1e-4
RANK4_REF_TOL = 1e-5
RANK4_CHANGE_MIN = 0.1

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "notes" / "results" / "identity-precision.json"
OUT_MD = ROOT / "notes" / "results" / "identity-precision.md"


def make_inputs(seed: int, n: int = N_INPUTS, dim: int = STATE_DIM) -> np.ndarray:
    """Generate n x dim iid standard normal rows normalized to L2 norm sqrt(2), float32."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, dim))
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x * (math.sqrt(2.0) / norms)
    return x.astype(np.float32)


def make_ortho_basis(seed: int, dim: int = STATE_DIM) -> np.ndarray:
    """Generate random orthogonal dim x dim basis via QR decomposition, float32."""
    rng = np.random.default_rng(seed + 10000)
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    return q.astype(np.float32)


def project_roundtrip(
    x: jax.Array,
    q_basis: jax.Array,
    precision: jax.lax.Precision | None = None,
) -> jax.Array:
    """Standalone orthogonal projection P(x) = (x @ Q.T) @ Q with runtime Q and explicit precision."""
    return jnp.matmul(jnp.matmul(x, q_basis.T, precision=precision), q_basis, precision=precision)


def rollout_proj_step_precision(
    model: core.Core,
    z0_batch: jax.Array,
    q_basis: jax.Array,
    horizon: int = HORIZON,
    precision: jax.lax.Precision | None = None,
    use_projection: bool = True,
) -> jax.Array:
    """Matched J174 rollout helper varying only projection matmul precision (or skipping projection)."""
    def one(z0: jax.Array) -> jax.Array:
        def step(s: jax.Array, _: None) -> tuple[jax.Array, jax.Array]:
            s = s + model.step_down(jax.nn.gelu(model.step_up(model.step_norm(s))))
            if use_projection:
                s = jnp.matmul(jnp.matmul(s, q_basis.T, precision=precision), q_basis, precision=precision)
            return s, s
        return jax.lax.scan(step, z0, None, length=horizon)[1]
    return jax.vmap(one)(z0_batch)


def _diff_stats_per_step(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Compute per-step and overall max absolute delta and RMS between (N, H, D) arrays."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    finite = bool(np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.all(np.isfinite(diff)))
    per_step_max = [float(np.max(np.abs(diff[:, t, :]))) for t in range(diff.shape[1])]
    per_step_rms = [float(np.sqrt(np.mean(diff[:, t, :] ** 2))) for t in range(diff.shape[1])]
    return {
        "finite": finite,
        "max_abs": float(np.max(np.abs(diff))),
        "rms": float(np.sqrt(np.mean(diff ** 2))),
        "per_step_max_abs": per_step_max,
        "per_step_rms": per_step_rms,
    }


def _diff_stats_2d(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Compute max absolute delta and RMS between (N, D) arrays."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    finite = bool(np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.all(np.isfinite(diff)))
    return {
        "finite": finite,
        "max_abs": float(np.max(np.abs(diff))),
        "rms": float(np.sqrt(np.mean(diff ** 2))),
    }


def _device_info() -> dict[str, str]:
    dev = jax.devices()[0]
    return {
        "jax_version": str(jax.__version__),
        "backend": str(jax.default_backend()),
        "device_kind": str(dev.device_kind),
        "platform": str(dev.platform),
    }


def run_seed(seed: int) -> dict[str, Any]:
    """Run all rollout and standalone precision checks for one seed."""
    model = core.Core(core.Config(state=STATE_DIM), jax.random.key(seed))
    z0_np = make_inputs(seed, N_INPUTS, STATE_DIM)
    eye_np = np.eye(STATE_DIM, dtype=np.float32)
    ortho_np = make_ortho_basis(seed, STATE_DIM)
    rank4_np = ortho_np[:RANK4_DIM].copy()

    z0_j = jnp.asarray(z0_np, dtype=jnp.float32)
    eye_j = jnp.asarray(eye_np, dtype=jnp.float32)
    ortho_j = jnp.asarray(ortho_np, dtype=jnp.float32)
    rank4_j = jnp.asarray(rank4_np, dtype=jnp.float32)

    highest = jax.lax.Precision.HIGHEST

    # J175 free vmap Core.think and J174 default identity
    free = np.asarray(jax.vmap(lambda z: model.think(z, HORIZON))(z0_j))
    j174_eye_default = np.asarray(subspace.rollout_proj_step(model, z0_j, eye_j, horizon=HORIZON))

    # Matched helper arms
    matched_no_proj = np.asarray(
        rollout_proj_step_precision(model, z0_j, eye_j, HORIZON, precision=None, use_projection=False)
    )
    matched_eye_default = np.asarray(
        rollout_proj_step_precision(model, z0_j, eye_j, HORIZON, precision=None, use_projection=True)
    )
    matched_eye_highest = np.asarray(
        rollout_proj_step_precision(model, z0_j, eye_j, HORIZON, precision=highest, use_projection=True)
    )
    matched_ortho_default = np.asarray(
        rollout_proj_step_precision(model, z0_j, ortho_j, HORIZON, precision=None, use_projection=True)
    )
    matched_ortho_highest = np.asarray(
        rollout_proj_step_precision(model, z0_j, ortho_j, HORIZON, precision=highest, use_projection=True)
    )
    matched_rank4_default = np.asarray(
        rollout_proj_step_precision(model, z0_j, rank4_j, HORIZON, precision=None, use_projection=True)
    )
    matched_rank4_highest = np.asarray(
        rollout_proj_step_precision(model, z0_j, rank4_j, HORIZON, precision=highest, use_projection=True)
    )

    rollout_vs_free = {
        "j174_eye_default": _diff_stats_per_step(j174_eye_default, free),
        "matched_no_proj": _diff_stats_per_step(matched_no_proj, free),
        "matched_eye_default": _diff_stats_per_step(matched_eye_default, free),
        "matched_eye_highest": _diff_stats_per_step(matched_eye_highest, free),
        "matched_ortho_default": _diff_stats_per_step(matched_ortho_default, free),
        "matched_ortho_highest": _diff_stats_per_step(matched_ortho_highest, free),
        "matched_rank4_default": _diff_stats_per_step(matched_rank4_default, free),
        "matched_rank4_highest": _diff_stats_per_step(matched_rank4_highest, free),
    }
    matched_default_vs_j174 = _diff_stats_per_step(matched_eye_default, j174_eye_default)

    # Standalone roundtrips outside scan
    sa_eye_default = np.asarray(project_roundtrip(z0_j, eye_j, precision=None))
    sa_eye_highest = np.asarray(project_roundtrip(z0_j, eye_j, precision=highest))
    sa_ortho_default = np.asarray(project_roundtrip(z0_j, ortho_j, precision=None))
    sa_ortho_highest = np.asarray(project_roundtrip(z0_j, ortho_j, precision=highest))
    sa_rank4_default = np.asarray(project_roundtrip(z0_j, rank4_j, precision=None))
    sa_rank4_highest = np.asarray(project_roundtrip(z0_j, rank4_j, precision=highest))

    rank4_ref_f64 = (z0_np.astype(np.float64) @ rank4_np.astype(np.float64).T) @ rank4_np.astype(np.float64)

    standalone_vs_input = {
        "eye_default": _diff_stats_2d(sa_eye_default, z0_np),
        "eye_highest": _diff_stats_2d(sa_eye_highest, z0_np),
        "ortho_default": _diff_stats_2d(sa_ortho_default, z0_np),
        "ortho_highest": _diff_stats_2d(sa_ortho_highest, z0_np),
        "rank4_default": _diff_stats_2d(sa_rank4_default, z0_np),
        "rank4_highest": _diff_stats_2d(sa_rank4_highest, z0_np),
    }
    standalone_rank4_vs_ref = {
        "rank4_default": _diff_stats_2d(sa_rank4_default, rank4_ref_f64),
        "rank4_highest": _diff_stats_2d(sa_rank4_highest, rank4_ref_f64),
    }

    return {
        "seed": seed,
        "rollout_vs_free": rollout_vs_free,
        "matched_default_vs_j174": matched_default_vs_j174,
        "standalone_vs_input": standalone_vs_input,
        "standalone_rank4_vs_ref": standalone_rank4_vs_ref,
    }


def evaluate_gates(seeds_data: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate all predeclared J176 PASS gates purely from saved metric arrays."""
    arms = {f"{basis}_{mode}" for basis in ("eye", "ortho", "rank4")
            for mode in ("default", "highest")}
    rollout = {"matched_" + name for name in arms} | {"matched_no_proj", "j174_eye_default"}

    def valid_pair(mx, rms):
        return all(type(x) in (float, int) and math.isfinite(x) for x in (mx, rms)) and 0 <= rms <= mx

    def valid_block(block, recurrent):
        if block["finite"] is not True or not valid_pair(block["max_abs"], block["rms"]):
            return False
        if not recurrent:
            return True
        peaks, rms = block["per_step_max_abs"], block["per_step_rms"]
        return (len(peaks) == len(rms) == HORIZON
                and all(valid_pair(m, r) for m, r in zip(peaks, rms))
                and max(peaks) == block["max_abs"]
                and math.isclose(math.hypot(*rms) / math.sqrt(HORIZON), block["rms"], rel_tol=1e-12))

    def valid_seed(row):
        rv = row["rollout_vs_free"]
        sa = row["standalone_vs_input"]
        ref = row["standalone_rank4_vs_ref"]
        return (set(rv) == rollout and set(sa) == arms
                and set(ref) == {"rank4_default", "rank4_highest"}
                and all(valid_block(b, True) for b in (*rv.values(), row["matched_default_vs_j174"]))
                and all(valid_block(b, False) for b in (*sa.values(), *ref.values())))

    try:
        valid = tuple(s["seed"] for s in seeds_data) == SEEDS and all(map(valid_seed, seeds_data))
    except (KeyError, TypeError, OverflowError, AttributeError):
        valid = False
    if not valid:
        return {"all_finite": False, "passed": False}

    all_finite = True
    j174_eye_exceeds = True
    matched_agrees_j174 = True
    no_proj_matches_free = True
    highest_id_ok = True
    highest_rank4_ref_ok = True
    rank4_changes_state = True

    for s in seeds_data:
        rvf = s["rollout_vs_free"]
        mvj = s["matched_default_vs_j174"]
        svi = s["standalone_vs_input"]
        svr = s["standalone_rank4_vs_ref"]

        if max(rvf["j174_eye_default"]["per_step_max_abs"]) <= EYE_FAIL_MIN:
            j174_eye_exceeds = False
        if mvj["max_abs"] > MATCH_TOL:
            matched_agrees_j174 = False
        if rvf["matched_no_proj"]["max_abs"] > MATCH_TOL:
            no_proj_matches_free = False
        if (
            max(rvf["matched_eye_highest"]["per_step_max_abs"]) > HIGHEST_ID_TOL
            or max(rvf["matched_ortho_highest"]["per_step_max_abs"]) > HIGHEST_ID_TOL
            or svi["eye_highest"]["max_abs"] > HIGHEST_ID_TOL
            or svi["ortho_highest"]["max_abs"] > HIGHEST_ID_TOL
        ):
            highest_id_ok = False
        if svr["rank4_highest"]["max_abs"] > RANK4_REF_TOL:
            highest_rank4_ref_ok = False
        if max(rvf["matched_rank4_highest"]["per_step_max_abs"]) <= RANK4_CHANGE_MIN:
            rank4_changes_state = False

    passed = bool(
        all_finite
        and j174_eye_exceeds
        and matched_agrees_j174
        and no_proj_matches_free
        and highest_id_ok
        and highest_rank4_ref_ok
        and rank4_changes_state
    )
    return {
        "all_finite": all_finite,
        "j174_eye_default_exceeds_1e4": j174_eye_exceeds,
        "matched_default_agrees_j174_le_1e6": matched_agrees_j174,
        "no_proj_matches_free_le_1e6": no_proj_matches_free,
        "highest_eye_and_ortho_le_1e4": highest_id_ok,
        "highest_rank4_standalone_ref_le_1e5": highest_rank4_ref_ok,
        "rank4_feedback_changes_gt_01": rank4_changes_state,
        "passed": passed,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    env = payload["environment"]
    g = payload["gates"]
    lines = [
        "# J176: Identity Projection Precision Check",
        "",
        f"**Overall:** {'PASS' if g['passed'] else 'FAIL'} | "
        f"**Backend:** `{env['backend']}` (`{env['device_kind']}`) | "
        f"**JAX:** `{env['jax_version']}`",
        "",
        "## Scope & Caveats",
        "- Untrained `Core(Config(state=64))` on synthetic `512x64` inputs (norm `sqrt(2)`), horizon `8`, seeds `1760, 1761, 1762`.",
        "- No training, no goal labels, no J175 rescoring, no global precision change.",
        "- Runtime dynamic basis matrices passed to `jnp.matmul(..., precision=None | HIGHEST)`.",
        "- No hardware mechanism or trained-model claims.",
        "",
        "## Gates",
        "",
        "| Gate | Result |",
        "|:---|:---|",
    ]
    for k, v in g.items():
        if k == "passed":
            continue
        lines.append(f"| `{k}` | {'PASS' if v else 'FAIL'} |")

    lines.extend([
        "",
        "## Per-Seed Rollout Max Abs Delta vs Free (Overall and Step 8)",
        "",
        "| Seed | Arm | Max Abs (all steps) | RMS (all steps) | Step 1 Max | Step 8 Max |",
        "|---:|:---|---:|---:|---:|---:|",
    ])
    for s in payload["seeds"]:
        seed = s["seed"]
        for arm, stats in s["rollout_vs_free"].items():
            lines.append(
                f"| {seed} | `{arm}` | {stats['max_abs']:.3e} | {stats['rms']:.3e} | "
                f"{stats['per_step_max_abs'][0]:.3e} | {stats['per_step_max_abs'][-1]:.3e} |"
            )
        mvj = s["matched_default_vs_j174"]
        lines.append(
            f"| {seed} | `matched_default_vs_j174` | {mvj['max_abs']:.3e} | {mvj['rms']:.3e} | "
            f"{mvj['per_step_max_abs'][0]:.3e} | {mvj['per_step_max_abs'][-1]:.3e} |"
        )

    lines.extend([
        "",
        "## Standalone Roundtrip Max Abs Delta",
        "",
        "| Seed | Case | Max Abs vs Input | RMS vs Input | Max Abs vs f64 Ref |",
        "|---:|:---|---:|---:|---:|",
    ])
    for s in payload["seeds"]:
        seed = s["seed"]
        for name, stats in s["standalone_vs_input"].items():
            ref = s["standalone_rank4_vs_ref"].get(name)
            ref_str = f"{ref['max_abs']:.3e}" if ref is not None else "-"
            lines.append(
                f"| {seed} | `{name}` | {stats['max_abs']:.3e} | {stats['rms']:.3e} | {ref_str} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    seeds_data = [run_seed(seed) for seed in SEEDS]
    gates = evaluate_gates(seeds_data)
    payload: dict[str, Any] = {
        "experiment": "J176-identity-precision",
        "config": {
            "seeds": list(SEEDS),
            "n_inputs": N_INPUTS,
            "state_dim": STATE_DIM,
            "horizon": HORIZON,
            "rank4_dim": RANK4_DIM,
            "dtype": "float32",
            "input_norm": math.sqrt(2.0),
            "thresholds": {
                "eye_fail_min": EYE_FAIL_MIN,
                "match_tol": MATCH_TOL,
                "highest_id_tol": HIGHEST_ID_TOL,
                "rank4_ref_tol": RANK4_REF_TOL,
                "rank4_change_min": RANK4_CHANGE_MIN,
            },
        },
        "environment": _device_info(),
        "gates": gates,
        "seeds": seeds_data,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    OUT_MD.write_text(render_markdown(payload))

    print(f"passed={gates['passed']} backend={payload['environment']['backend']} device={payload['environment']['device_kind']}")
    for k, v in gates.items():
        if k != "passed":
            print(f"  {k}={v}")


if __name__ == "__main__":
    main()
