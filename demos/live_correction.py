"""J749-live-correction: Run one frozen dual-memory correction & retrieval rollout.

Runs a single clip with the frozen ``rotated_2902`` policy via
``demos.goal_correction.run_correction_demo`` (single condition, single delay,
single initial goal, ``controls=("dual",)``, ``dual=True``), writes a
self-contained interactive HTML replay with ``render_html`` and ``write_html``,
and prints the ordered action text plus the final evidence verdict and read
count.

Attribution:
    Uses authored dual-memory routing (no promotion). Static examples remain.
    Never claims observed evidence when absent. No server or arbitrary user
    paths are embedded in the generated HTML.

CLI:
    python -m demos.live_correction INPUT OUT \\
        --seed 11 --order 0 --delay 1 --initial 0 \\
        --condition pulse_revise --mode clean
"""

from __future__ import annotations

import argparse
from experiments.memory_world import MODES
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, TextIO, Tuple
import sys

POLICY_NAME: str = "rotated_2902"
REQUIRED_INPUT_FILES: Tuple[str, ...] = (
    "base",
    "pred",
    "read",
    "compact",
    "trained",
    "gate.npz",
)
CONDITION_SPECS: Mapping[str, Tuple[str, str, str]] = {
    "pulse_retain": ("pulse_retain", "pulse", "retain"),
    "pulse_revise": ("pulse_revise", "pulse", "revise"),
    "sustained_revise": ("sustained_revise", "sustained", "revise"),
    "erased_revise": ("erased_revise", "erased", "revise"),
}


def _get_goal_correction() -> Any:
    from demos import goal_correction

    return goal_correction


def _get_dual_memory() -> Any:
    from experiments import dual_memory

    return dual_memory


def _get_visible_bridge() -> Any:
    from experiments import visible_bridge

    return visible_bridge


def resolve_input_paths(input_dir: Path | str) -> dict[str, Path]:
    """Validate INPUT directory and return paths for all required artifacts."""
    root = Path(input_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {root}")
    paths: dict[str, Path] = {}
    missing: list[str] = []
    for name in REQUIRED_INPUT_FILES:
        candidate = root / name
        if not candidate.exists():
            missing.append(name)
        paths[name] = candidate
    if missing:
        raise FileNotFoundError(
            f"Missing required input files in {root}: {', '.join(missing)}"
        )
    return paths


def print_rollout_summary(result: Mapping[str, Any], *, stream: Optional[TextIO] = None) -> None:
    """Summarize the evidence grader after the runner has streamed each action."""
    out = sys.stdout if stream is None else stream
    clip, = result["clips"]
    if clip["unsupported_answer"]:
        verdict = "unsupported answer"
    elif clip["success"]:
        verdict = "passed evidence checks"
    else:
        verdict = "failed evidence checks"
    print(f'{result["policy_name"]} · authored routing · no promotion', file=out)
    unit = "read" if clip["reads"] == 1 else "reads"
    print(f'{result["mode"]} · {clip["terminated_by"]} · {verdict} · {clip["reads"]} {unit}', file=out)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m demos.live_correction",
        description=(
            "Run one frozen rotated_2902 dual-memory correction/retrieval rollout "
            "and write a self-contained HTML replay (authored routing, no promotion)."
        ),
    )
    parser.add_argument("input", type=Path, help="Directory with base, pred, read, compact, trained, gate.npz.")
    parser.add_argument("out", type=Path, help="Fresh output HTML file path.")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--order", type=int, choices=(0, 1), default=0)
    parser.add_argument("--delay", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--initial", type=int, choices=(0, 1), default=0)
    parser.add_argument(
        "--condition",
        choices=tuple(CONDITION_SPECS.keys()),
        default="pulse_revise",
    )
    parser.add_argument("--mode", choices=MODES, default="clean")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    out_path = Path(args.out)
    if out_path.exists():
        raise FileExistsError(f"Output file already exists: {out_path}")

    paths = resolve_input_paths(args.input)

    gc = _get_goal_correction()
    vb = _get_visible_bridge()
    dm = _get_dual_memory()

    base_bundle = vb.load_bundle(
        paths["base"],
        paths["pred"],
        paths["read"],
        paths["compact"],
        paths["trained"],
        POLICY_NAME,
    )
    gate = gc.load_gate(paths["gate.npz"])
    bundle = dm.augment(base_bundle, gate)

    condition = CONDITION_SPECS[args.condition]
    result = gc.run_correction_demo(
        bundle,
        policy_name=POLICY_NAME,
        seed=int(args.seed),
        delays=(int(args.delay),),
        order=int(args.order),
        initial_goals=(int(args.initial),),
        conditions=(condition,),
        controls=("dual",),
        mode=str(args.mode),
        dual=True,
    )

    print_rollout_summary(result)
    html_text = gc.render_html(result)
    gc.write_html(out_path, html_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
