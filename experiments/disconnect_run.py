"""J488-disconnect-run: Paired connected vs offline revisit evaluation runner.

Evaluates frozen J480 ``investigate_fit.load_all(fit_dir)`` policies (plus
``revisit_run`` scripted controls) on:
  - ``connected.jsonl``: original ``experiments.revisit_world.cases``
  - ``offline.jsonl``: identical keys with ``dataclasses.replace(world, memory=None)``

Both archives are generated via ``experiments.revisit_run.run_eval`` with no
action masks. Refuses to overwrite an existing output directory or archive.

All sibling ``experiments.*`` imports are lazy so isolated DEV tests can run
with injected mocks or random policies.

CLI:
    python -m experiments.disconnect_run --fit DIR --out NEWDIR
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Sequence, Tuple

EXPERIMENT_ID: str = "J488-disconnect-run"
DEFAULT_SEED: int = 488000
DEFAULT_N: int = 32
DEFAULT_DELAYS: Tuple[int, ...] = (1, 2)

CONNECTED_FILENAME: str = "connected.jsonl"
OFFLINE_FILENAME: str = "offline.jsonl"


def _get_revisit_world():
    from experiments import revisit_world

    return revisit_world


def _get_revisit_run():
    from experiments import revisit_run

    return revisit_run


def _get_investigate_fit():
    from experiments import investigate_fit

    return investigate_fit


def offline_cases(
    seed: int,
    n: int,
    delays: Sequence[int] = DEFAULT_DELAYS,
) -> Iterator[Tuple[Any, Any]]:
    """Yield ``(key, dataclasses.replace(world, memory=None))`` for revisit cases."""
    rw = _get_revisit_world()
    for key, world in rw.cases(int(seed), int(n), tuple(int(d) for d in delays)):
        yield key, replace(world, memory=None)


def run(
    policies: Mapping[str, Mapping[str, Any]],
    root: Path | str,
    *,
    seed: int = DEFAULT_SEED,
    n: int = DEFAULT_N,
    delays: Sequence[int] = DEFAULT_DELAYS,
    step_fn: Optional[Callable[[Mapping[str, Any], Any, Any], Any]] = None,
) -> Dict[str, Any]:
    """Run paired connected and offline revisit evaluations into a new directory.

    Writes ``connected.jsonl`` and ``offline.jsonl`` under ``root`` via
    ``revisit_run.run_eval``. Refuses to overwrite an existing ``root`` or
    existing archive files.
    """
    out_dir = Path(root)
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")

    connected_path = out_dir / CONNECTED_FILENAME
    offline_path = out_dir / OFFLINE_FILENAME
    if connected_path.exists() or offline_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing archive in: {out_dir}")

    out_dir.mkdir(parents=True, exist_ok=False)

    rw = _get_revisit_world()
    rr = _get_revisit_run()
    delay_tuple = tuple(int(d) for d in delays)

    connected_rows = rr.run_eval(
        policies,
        connected_path,
        seed=int(seed),
        n=int(n),
        delays=delay_tuple,
        cases_fn=rw.cases,
        step_fn=step_fn,
    )
    offline_rows = rr.run_eval(
        policies,
        offline_path,
        seed=int(seed),
        n=int(n),
        delays=delay_tuple,
        cases_fn=offline_cases,
        step_fn=step_fn,
    )

    return {
        "connected": connected_path,
        "offline": offline_path,
        "connected_rows": connected_rows,
        "offline_rows": offline_rows,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m experiments.disconnect_run",
        description=f"{EXPERIMENT_ID} paired connected vs offline revisit runner.",
    )
    parser.add_argument(
        "--fit",
        type=Path,
        required=True,
        help="Directory with J480 investigate_fit checkpoints, manifest, and sidecar.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New output directory for connected.jsonl and offline.jsonl (refuses overwrite).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    out_dir = Path(args.out)
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")
    policies = _get_investigate_fit().load_all(Path(args.fit))
    result = run(policies, out_dir)
    print(
        f"wrote {result['connected_rows']} connected and "
        f"{result['offline_rows']} offline rows to {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
