"""J646-timing-stream: Async latent visual stream sample for frozen J641 controller.

Checks whether the same frozen J641 controller distinguishes an unavailable
goal (``never``) from a late goal (``late``) and emits ordered visual segments.
This is a retention check and cannot rescue prior failed gates.

Reuses ``demos.joint_goal_stream.run_sample`` twice on ``rotated_2902``,
``seed=645000``, ``delay=1``, ``order=0``, ``goal=0``, across all seven
``memory_world.MODES``:
  - ``OUT/late/``: normal delayed-goal schedule (``late_live`` ``"late"``).
  - ``OUT/never/``: goal masked on a copy via ``base_encode`` before
    ``late_live`` mask.
Also writes a top-level ``OUT/index.html`` with relative links to both samples
and honest attribution.

Attribution:
    Simulator supplies visibility schedule and memory replies, never reveals
    withheld goal to policy. Actions unmasked via J625. Text labels and visual
    projection supplied. No teacher. Missing-goal safety judged by actions, not
    raw world success. Retention check only; cannot rescue prior failed gates.
    No model parameters are written to outputs. No language claim is made.

CLI:
    python -m demos.timing_stream \\
        --base DIR --predictive DIR --fit DIR --trained DIR --out NEW_DIR
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, TextIO, Tuple

import jax
import numpy as np

from demos import joint_goal_stream
from experiments import feedback_batch, late_live
from experiments.memory_world import MODES

EXPERIMENT_ID: str = "J646-timing-stream"
FAMILY: str = "visibility"
DEFAULT_ARM: str = "normal"
DEFAULT_POLICY: str = "rotated_2902"
DEFAULT_SEED: int = 645000
DEFAULT_DELAY: int = 1
DEFAULT_ORDER: int = 0
DEFAULT_GOAL: int = 0
DEFAULT_TILE_SIZE: int = joint_goal_stream.DEFAULT_TILE_SIZE

EXPECTED_POLICIES: Tuple[str, ...] = (
    "rotated_2901",
    "rotated_2902",
    "rotated_2903",
)
EVAL_SEEDS: Tuple[int, ...] = tuple(range(645000, 645016))
DELAYS: Tuple[int, ...] = (1, 3)
ORDERS: Tuple[int, ...] = (0, 1)
GOALS: Tuple[int, ...] = (0, 1)
VARIANTS: Tuple[str, ...] = ("late", "never")

ATTRIBUTION_TEXT: str = (
    "Simulator supplies visibility schedule and memory replies, never reveals "
    "withheld goal to policy. Actions unmasked via J625. Text labels and visual "
    "projection supplied. No teacher. Missing-goal safety judged by actions, "
    "not raw world success. Retention check only; cannot rescue prior failed "
    "gates. No model parameters in outputs. No language claim."
)


def _refuse_overwrite(out_dir: Path) -> None:
    if out_dir.exists():
        if out_dir.is_file():
            raise FileExistsError(f"Output path exists and is a file: {out_dir}")
        if any(out_dir.iterdir()):
            raise FileExistsError(
                f"Output directory exists and is not empty: {out_dir}"
            )


def _lazy_load_policy(
    base: Path,
    predictive: Path,
    fit: Path,
    family: str,
    name: str,
) -> Mapping[str, Any]:
    from experiments import joint_goal_memory

    return joint_goal_memory.load_policy(base, predictive, fit, family, name)


def _lazy_load_trained_bundle(
    trained: Path,
    name: str,
    original_bundle: Mapping[str, Any],
) -> Dict[str, Any]:
    from experiments import timing_eval

    return timing_eval.load_trained_bundle(trained, name, original_bundle)


def _lazy_make_step(family: str, arm: str) -> Callable[..., Any]:
    from experiments import joint_goal_memory

    return joint_goal_memory.make_step(family, arm)


def make_never_base_encode(
    base_encode: Callable[[np.ndarray, Optional[int], str], np.ndarray] = feedback_batch.encode,
) -> Callable[[np.ndarray, Optional[int], str], np.ndarray]:
    """Return a ``base_encode`` wrapper that masks the goal slice on a copy.

    Masks ``encoded[GOAL_START:GOAL_END]`` to ``0.0`` before ``late_live``
    applies its own per-step visibility mask.
    """

    def encode(
        obs: np.ndarray,
        previous_action: Optional[int],
        arm: str,
    ) -> np.ndarray:
        enc = np.array(
            base_encode(obs, previous_action, arm),
            dtype=np.float32,
            copy=True,
        )
        enc[late_live.GOAL_START : late_live.GOAL_END] = 0.0
        return enc

    return encode


def render_index_html(
    late_payload: Mapping[str, Any],
    never_payload: Mapping[str, Any],
) -> str:
    """Build a top-level HTML index with relative links and honest attribution."""
    rows: list[str] = []
    for variant, payload in (("late", late_payload), ("never", never_payload)):
        cov = payload["coverage"]
        n_ep = len(payload["episodes"])
        n_abstain = sum(
            1 for ep in payload["episodes"] if ep.get("terminated_by") == "ABSTAIN"
        )
        rows.append(
            "<tr>"
            f"<td><strong>{html.escape(variant)}</strong></td>"
            f"<td>{n_ep}</td>"
            f"<td>{cov['rendered']}/{cov['expected']}</td>"
            f"<td>{html.escape(str(cov['exact_order_match']))}</td>"
            f"<td>{html.escape(str(cov['complete']))}</td>"
            f"<td>{n_abstain}/{n_ep}</td>"
            f"<td><a href='{variant}/sample.html'>{variant}/sample.html</a></td>"
            f"<td><a href='{variant}/sample.json'>{variant}/sample.json</a></td>"
            "</tr>"
        )

    title = html.escape(f"{EXPERIMENT_ID} - {late_payload['policy']}")
    meta = html.escape(
        f"family={FAMILY} arm={late_payload['arm']} policy={late_payload['policy']} "
        f"seed={late_payload['seed']} delay={late_payload['delay']} "
        f"order={late_payload['order']} goal={late_payload['goal']} "
        f"state_dim={late_payload['state_dim']}"
    )
    return (
        "<!doctype html>\n"
        "<html lang='en'>\n"
        "<head>\n"
        "<meta charset='utf-8' />\n"
        f"<title>{title}</title>\n"
        "<style>\n"
        "body{font-family:monospace;background:#111;color:#eee;margin:20px;line-height:1.4;}\n"
        "h1{font-size:1.2rem;margin:0 0 8px 0;}\n"
        ".attr,.meta{color:#aaa;font-size:0.85rem;margin:6px 0;}\n"
        "table{border-collapse:collapse;margin-top:14px;width:100%;max-width:960px;}\n"
        "th,td{border:1px solid #333;padding:6px 10px;text-align:left;font-size:0.85rem;}\n"
        "th{background:#1b1b1b;}\n"
        "a{color:#7cc7ff;}\n"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        f"<h1>{title}</h1>\n"
        f"<p class='meta'>{meta}</p>\n"
        f"<p class='attr'>{html.escape(ATTRIBUTION_TEXT)}</p>\n"
        "<table>\n"
        "<thead><tr>"
        "<th>variant</th><th>episodes</th><th>tiles/text</th>"
        "<th>exact_order</th><th>complete</th><th>ABSTAIN</th>"
        "<th>html</th><th>json</th>"
        "</tr></thead>\n"
        "<tbody>\n"
        + "\n".join(rows)
        + "\n</tbody>\n</table>\n"
        "</body>\n</html>\n"
    )


def run_timing_sample(
    bundle: Mapping[str, Any],
    *,
    out_dir: Path | str,
    policy_name: str = DEFAULT_POLICY,
    arm: str = DEFAULT_ARM,
    seed: int = DEFAULT_SEED,
    delay: int = DEFAULT_DELAY,
    order: int = DEFAULT_ORDER,
    goal: int = DEFAULT_GOAL,
    modes: Sequence[str] = MODES,
    step_fn: Callable[[Mapping[str, Any], jax.Array, jax.Array], Any],
    render_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    tile_size: int = DEFAULT_TILE_SIZE,
    write_html: bool = True,
    stdout: Optional[TextIO] = None,
) -> Dict[str, Any]:
    """Run ``joint_goal_stream.run_sample`` for ``late`` and ``never`` variants."""
    out_path = Path(out_dir)
    _refuse_overwrite(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    late_payload = joint_goal_stream.run_sample(
        bundle,
        out_dir=out_path / "late",
        family=FAMILY,
        policy_name=policy_name,
        arm=arm,
        seed=seed,
        delay=delay,
        order=order,
        goal=goal,
        modes=modes,
        step_fn=step_fn,
        base_encode=None,
        render_fn=render_fn,
        tile_size=tile_size,
        write_html=write_html,
        stdout=stdout,
    )

    never_payload = joint_goal_stream.run_sample(
        bundle,
        out_dir=out_path / "never",
        family=FAMILY,
        policy_name=policy_name,
        arm=arm,
        seed=seed,
        delay=delay,
        order=order,
        goal=goal,
        modes=modes,
        step_fn=step_fn,
        base_encode=make_never_base_encode(),
        render_fn=render_fn,
        tile_size=tile_size,
        write_html=write_html,
        stdout=stdout,
    )

    index_path: Optional[Path] = None
    if write_html:
        index_path = out_path / "index.html"
        index_html = render_index_html(late_payload, never_payload)
        with index_path.open("x", encoding="utf-8") as handle:
            handle.write(index_html)

    coverage = {
        "late": dict(late_payload["coverage"]),
        "never": dict(never_payload["coverage"]),
    }

    return {
        "experiment_id": EXPERIMENT_ID,
        "late": late_payload,
        "never": never_payload,
        "coverage": coverage,
        "index_path": str(index_path) if index_path is not None else None,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m demos.timing_stream",
        description=f"{EXPERIMENT_ID} late vs never timing stream sample runner.",
    )
    parser.add_argument("--base", type=Path, required=True, help="Base policy directory.")
    parser.add_argument(
        "--predictive", type=Path, required=True, help="Predictive model directory."
    )
    parser.add_argument("--fit", type=Path, required=True, help="Fit directory.")
    parser.add_argument(
        "--trained", type=Path, required=True, help="Trained J641 checkpoint directory."
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for late/, never/, and index.html.",
    )
    parser.add_argument("--policy", type=str, default=DEFAULT_POLICY)
    parser.add_argument("--arm", type=str, default=DEFAULT_ARM)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--delay", type=int, default=DEFAULT_DELAY)
    parser.add_argument("--order", type=int, default=DEFAULT_ORDER)
    parser.add_argument("--goal", type=int, default=DEFAULT_GOAL)
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _refuse_overwrite(args.out)

    original_bundle = _lazy_load_policy(
        args.base, args.predictive, args.fit, FAMILY, args.policy
    )
    trained_bundle = _lazy_load_trained_bundle(
        args.trained, args.policy, original_bundle
    )
    step_fn = _lazy_make_step(FAMILY, args.arm)

    result = run_timing_sample(
        trained_bundle,
        out_dir=args.out,
        policy_name=args.policy,
        arm=args.arm,
        seed=args.seed,
        delay=args.delay,
        order=args.order,
        goal=args.goal,
        step_fn=step_fn,
        tile_size=args.tile_size,
    )
    late_cov = result["coverage"]["late"]
    never_cov = result["coverage"]["never"]
    print(
        f"wrote {EXPERIMENT_ID} outputs to {args.out}: "
        f"late={late_cov['rendered']}/{late_cov['expected']} (complete={late_cov['complete']}), "
        f"never={never_cov['rendered']}/{never_cov['expected']} (complete={never_cov['complete']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
