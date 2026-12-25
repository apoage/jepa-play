"""J177: Test whether float64 dense coordinate roundtrips preserve recurrent states.

Compares float32 QR basis (float32 arithmetic), the same rounded basis promoted
to float64 (float64 arithmetic, descriptive only), and native float64 QR basis
(float64 arithmetic) inside the J176-matched 8-step rollout and standalone
roundtrips. Includes float64 eye and native float64 rank-4 controls.

No training, no goal labels, no global precision changes.

Usage:
    XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 orch-res run gpu -- \\
        .venv/bin/python -m experiments.dense_roundtrip
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from experiments import identity_precision as ip
from jepa_play import core

SEEDS = ip.SEEDS
N_INPUTS = ip.N_INPUTS
STATE_DIM = ip.STATE_DIM
HORIZON = ip.HORIZON
RANK4_DIM = ip.RANK4_DIM

F32_FAIL_MIN = 1e-4
MATCH_TOL = 1e-6
F64_ID_TOL = 1e-4
RANK4_REF_TOL = 1e-5
RANK4_CHANGE_MIN = 0.1

ARMS = (
    "f32_ortho",
    "promoted_f64_ortho",
    "native_f64_ortho",
    "f64_eye",
    "native_f64_rank4",
)
ROLLOUT_ARMS = ("no_proj",) + ARMS

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "notes" / "results" / "dense-roundtrip.json"
OUT_MD = ROOT / "notes" / "results" / "dense-roundtrip.md"


def make_ortho_basis_f64(seed: int, dim: int = STATE_DIM) -> np.ndarray:
    """Generate random orthogonal dim x dim basis via QR in native float64."""
    rng = np.random.default_rng(seed + 10000)
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    return np.asarray(q, dtype=np.float64)


def project_roundtrip_f64(x: jax.Array, q_basis: jax.Array) -> jax.Array:
    """Standalone orthogonal projection in local float64 context, cast to float32."""
    highest = jax.lax.Precision.HIGHEST
    with jax.enable_x64():
        x64 = jnp.asarray(x, dtype=jnp.float64)
        q64 = jnp.asarray(q_basis, dtype=jnp.float64)
        out64 = jnp.matmul(
            jnp.matmul(x64, q64.T, precision=highest),
            q64,
            precision=highest,
        )
    return out64.astype(jnp.float32)


def rollout_proj_step_f64(
    model: core.Core,
    z0_batch: jax.Array,
    q_basis: jax.Array,
    horizon: int = HORIZON,
    use_projection: bool = True,
) -> jax.Array:
    """J176-matched rollout with predictor in float32 and projection in local float64."""
    highest = jax.lax.Precision.HIGHEST

    def one(z0: jax.Array) -> jax.Array:
        def step(s: jax.Array, _: None) -> tuple[jax.Array, jax.Array]:
            s = s + model.step_down(jax.nn.gelu(model.step_up(model.step_norm(s))))
            if use_projection:
                with jax.enable_x64():
                    s64 = jnp.asarray(s, dtype=jnp.float64)
                    q64 = jnp.asarray(q_basis, dtype=jnp.float64)
                    s64 = jnp.matmul(
                        jnp.matmul(s64, q64.T, precision=highest),
                        q64,
                        precision=highest,
                    )
                s = s64.astype(jnp.float32)
            return s, s

        return jax.lax.scan(step, z0, None, length=horizon)[1]

    return jax.vmap(one)(z0_batch)


def run_seed(seed: int) -> dict[str, Any]:
    """Run all dense roundtrip rollout and standalone checks for one seed."""
    model = core.Core(core.Config(state=STATE_DIM), jax.random.key(seed))
    z0_np = ip.make_inputs(seed, N_INPUTS, STATE_DIM)
    ortho_f32_np = ip.make_ortho_basis(seed, STATE_DIM)
    ortho_f64_native_np = make_ortho_basis_f64(seed, STATE_DIM)
    ortho_f64_promoted_np = ortho_f32_np.astype(np.float64)
    eye_f64_np = np.eye(STATE_DIM, dtype=np.float64)
    rank4_f64_np = ortho_f64_native_np[:RANK4_DIM].copy()

    native_cast_matches_j176 = bool(
        np.array_equal(ortho_f64_native_np.astype(np.float32), ortho_f32_np)
    )

    z0_j = jnp.asarray(z0_np, dtype=jnp.float32)
    ortho_f32_j = jnp.asarray(ortho_f32_np, dtype=jnp.float32)
    highest = jax.lax.Precision.HIGHEST

    free = np.asarray(jax.vmap(lambda z: model.think(z, HORIZON))(z0_j))
    no_proj = np.asarray(
        ip.rollout_proj_step_precision(
            model, z0_j, ortho_f32_j, HORIZON, precision=highest, use_projection=False
        )
    )
    f32_ortho_r = np.asarray(
        ip.rollout_proj_step_precision(
            model, z0_j, ortho_f32_j, HORIZON, precision=highest, use_projection=True
        )
    )

    with jax.enable_x64():
        ortho_prom_j = jnp.asarray(ortho_f64_promoted_np, dtype=jnp.float64)
        ortho_nat_j = jnp.asarray(ortho_f64_native_np, dtype=jnp.float64)
        eye_f64_j = jnp.asarray(eye_f64_np, dtype=jnp.float64)
        rank4_f64_j = jnp.asarray(rank4_f64_np, dtype=jnp.float64)

        promoted_r = np.asarray(rollout_proj_step_f64(model, z0_j, ortho_prom_j, HORIZON))
        native_r = np.asarray(rollout_proj_step_f64(model, z0_j, ortho_nat_j, HORIZON))
        eye_r = np.asarray(rollout_proj_step_f64(model, z0_j, eye_f64_j, HORIZON))
        rank4_r = np.asarray(rollout_proj_step_f64(model, z0_j, rank4_f64_j, HORIZON))

        sa_promoted = np.asarray(project_roundtrip_f64(z0_j, ortho_prom_j))
        sa_native = np.asarray(project_roundtrip_f64(z0_j, ortho_nat_j))
        sa_eye = np.asarray(project_roundtrip_f64(z0_j, eye_f64_j))
        sa_rank4 = np.asarray(project_roundtrip_f64(z0_j, rank4_f64_j))

    sa_f32 = np.asarray(ip.project_roundtrip(z0_j, ortho_f32_j, precision=highest))
    rank4_ref_f64 = (z0_np.astype(np.float64) @ rank4_f64_np.T) @ rank4_f64_np

    return {
        "seed": seed,
        "native_cast_matches_j176": native_cast_matches_j176,
        "rollout_vs_free": {
            "no_proj": ip._diff_stats_per_step(no_proj, free),
            "f32_ortho": ip._diff_stats_per_step(f32_ortho_r, free),
            "promoted_f64_ortho": ip._diff_stats_per_step(promoted_r, free),
            "native_f64_ortho": ip._diff_stats_per_step(native_r, free),
            "f64_eye": ip._diff_stats_per_step(eye_r, free),
            "native_f64_rank4": ip._diff_stats_per_step(rank4_r, free),
        },
        "standalone_vs_input": {
            "f32_ortho": ip._diff_stats_2d(sa_f32, z0_np),
            "promoted_f64_ortho": ip._diff_stats_2d(sa_promoted, z0_np),
            "native_f64_ortho": ip._diff_stats_2d(sa_native, z0_np),
            "f64_eye": ip._diff_stats_2d(sa_eye, z0_np),
            "native_f64_rank4": ip._diff_stats_2d(sa_rank4, z0_np),
        },
        "standalone_native_rank4_vs_ref": ip._diff_stats_2d(sa_rank4, rank4_ref_f64),
    }


def evaluate_gates(seeds_data: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate all predeclared J177 PASS gates purely from saved metric arrays."""
    def valid_pair(mx: Any, rms: Any) -> bool:
        return (
            all(type(x) in (float, int) and math.isfinite(x) for x in (mx, rms))
            and 0 <= rms <= mx
        )

    def valid_block(block: Any, recurrent: bool) -> bool:
        if block["finite"] is not True or not valid_pair(block["max_abs"], block["rms"]):
            return False
        if not recurrent:
            return True
        peaks, rms = block["per_step_max_abs"], block["per_step_rms"]
        return (
            len(peaks) == len(rms) == HORIZON
            and all(valid_pair(m, r) for m, r in zip(peaks, rms))
            and max(peaks) == block["max_abs"]
            and math.isclose(math.hypot(*rms) / math.sqrt(HORIZON), block["rms"], rel_tol=1e-12)
        )

    def valid_seed(row: Any) -> bool:
        if type(row["native_cast_matches_j176"]) is not bool:
            return False
        rv = row["rollout_vs_free"]
        sa = row["standalone_vs_input"]
        ref = row["standalone_native_rank4_vs_ref"]
        return (
            set(rv) == set(ROLLOUT_ARMS)
            and set(sa) == set(ARMS)
            and all(valid_block(b, True) for b in rv.values())
            and all(valid_block(b, False) for b in (*sa.values(), ref))
        )

    try:
        valid = (
            isinstance(seeds_data, list)
            and tuple(s["seed"] for s in seeds_data) == SEEDS
            and all(map(valid_seed, seeds_data))
        )
    except (KeyError, TypeError, OverflowError, AttributeError):
        valid = False
    if not valid:
        return {"all_finite": False, "passed": False}

    all_finite = True
    f32_exceeds = True
    no_proj_ok = True
    native_f64_id_ok = True
    rank4_ref_ok = True
    rank4_change_ok = True
    cast_ok = True

    for s in seeds_data:
        rvf = s["rollout_vs_free"]
        svi = s["standalone_vs_input"]
        svr = s["standalone_native_rank4_vs_ref"]

        if not s["native_cast_matches_j176"]:
            cast_ok = False
        if max(rvf["f32_ortho"]["per_step_max_abs"]) <= F32_FAIL_MIN:
            f32_exceeds = False
        if rvf["no_proj"]["max_abs"] > MATCH_TOL:
            no_proj_ok = False
        if (
            max(rvf["native_f64_ortho"]["per_step_max_abs"]) > F64_ID_TOL
            or max(rvf["f64_eye"]["per_step_max_abs"]) > F64_ID_TOL
            or svi["native_f64_ortho"]["max_abs"] > F64_ID_TOL
            or svi["f64_eye"]["max_abs"] > F64_ID_TOL
        ):
            native_f64_id_ok = False
        if svr["max_abs"] > RANK4_REF_TOL:
            rank4_ref_ok = False
        if max(rvf["native_f64_rank4"]["per_step_max_abs"]) <= RANK4_CHANGE_MIN:
            rank4_change_ok = False

    passed = bool(
        all_finite
        and cast_ok
        and f32_exceeds
        and no_proj_ok
        and native_f64_id_ok
        and rank4_ref_ok
        and rank4_change_ok
    )
    return {
        "all_finite": all_finite,
        "native_cast_matches_j176": cast_ok,
        "f32_ortho_feedback_gt_1e4": f32_exceeds,
        "no_proj_matches_free_le_1e6": no_proj_ok,
        "native_f64_ortho_and_eye_le_1e4": native_f64_id_ok,
        "native_rank4_standalone_ref_le_1e5": rank4_ref_ok,
        "native_rank4_feedback_changes_gt_01": rank4_change_ok,
        "passed": passed,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    env = payload["environment"]
    g = payload["gates"]
    lines = [
        "# J177: Dense Coordinate Roundtrip Check",
        "",
        f"**Overall:** {'PASS' if g['passed'] else 'FAIL'} | "
        f"**Backend:** `{env['backend']}` (`{env['device_kind']}`) | "
        f"**JAX:** `{env['jax_version']}`",
        "",
        "## Scope & Caveats",
        "- Untrained `Core(Config(state=64))` on synthetic `512x64` inputs (norm `sqrt(2)`), horizon `8`, seeds `1760, 1761, 1762`.",
        "- No training, no goal labels, no global precision change; local `jax.enable_x64()` around projection rollouts with float32 predictor inputs and weights, cast to `float32` before feedback.",
        "- `promoted_f64_ortho` is descriptive only.",
        "- Fixed `HIGHEST` precision on both projection matmuls.",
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
        "## Per-Seed Rollout Max Abs Delta vs Free",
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

    lines.extend([
        "",
        "## Standalone Roundtrip Max Abs Delta",
        "",
        "| Seed | Arm | Max Abs vs Input | RMS vs Input | Max Abs vs f64 Ref |",
        "|---:|:---|---:|---:|---:|",
    ])
    for s in payload["seeds"]:
        seed = s["seed"]
        for name, stats in s["standalone_vs_input"].items():
            ref_str = (
                f"{s['standalone_native_rank4_vs_ref']['max_abs']:.3e}"
                if name == "native_f64_rank4"
                else "-"
            )
            lines.append(
                f"| {seed} | `{name}` | {stats['max_abs']:.3e} | {stats['rms']:.3e} | {ref_str} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    seeds_data = [run_seed(seed) for seed in SEEDS]
    gates = evaluate_gates(seeds_data)
    payload: dict[str, Any] = {
        "experiment": "J177-dense-roundtrip",
        "config": {
            "seeds": list(SEEDS),
            "n_inputs": N_INPUTS,
            "state_dim": STATE_DIM,
            "horizon": HORIZON,
            "rank4_dim": RANK4_DIM,
            "predictor_dtype": "float32",
            "input_norm": math.sqrt(2.0),
            "precision": "HIGHEST",
            "thresholds": {
                "f32_fail_min": F32_FAIL_MIN,
                "match_tol": MATCH_TOL,
                "f64_id_tol": F64_ID_TOL,
                "rank4_ref_tol": RANK4_REF_TOL,
                "rank4_change_min": RANK4_CHANGE_MIN,
            },
        },
        "environment": ip._device_info(),
        "gates": gates,
        "seeds": seeds_data,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    OUT_MD.write_text(render_markdown(payload))

    print(
        f"passed={gates['passed']} backend={payload['environment']['backend']} "
        f"device={payload['environment']['device_kind']}"
    )
    for k, v in gates.items():
        if k != "passed":
            print(f"  {k}={v}")


if __name__ == "__main__":
    main()
