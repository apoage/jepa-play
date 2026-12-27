"""Run the two-preview consequence prediction comparison (J606)."""
from __future__ import annotations

import argparse
import json

import numpy as np
from pathlib import Path

from experiments import mixed_controls, mixed_world, predictive_eval, predictive_fit


def decision(scores, audit):
    """Apply both additional J606 gates to the complete model and control grid."""
    if not all(np.isfinite(v).all() for v in audit.values()):
        raise ValueError("Nonfinite audit")
    report = mixed_controls.evaluate_audit(audit)
    if not report["full_oracle_exact"]:
        raise ValueError("Destination law mismatch")
    controls = report["controls"]
    passed = True
    margins = {}
    for seed in ("11", "12", "13"):
        cells = scores["arms"]["jepa"][seed]
        ok, _ = predictive_eval.evaluate_gate_for_seed(cells)
        passed &= ok
        margins[seed] = {}
        for key, oracle in controls["full_oracle"].items():
            if any(oracle[k] != 32 for k in ("match_groups", "choice_groups", "total_groups")):
                raise ValueError("Incomplete authored control")
            c = cells[key]
            if c["total_groups"] != 32 or not all(np.isfinite(v) for v in c.values()):
                raise ValueError("Invalid predictive cell")
            copy = controls["raw_copy"][key]
            margins[seed][key] = {
                "match": c["match_groups"] - copy["match_groups"],
                "choice": c["choice_groups"] - copy["choice_groups"],
                "partner": c["choice_groups"] - controls["same_side_oracle"][key]["choice_groups"],
            }
    rows = [v for cells in margins.values() for v in cells.values()]
    if len(rows) != 12:
        raise ValueError("Incomplete margin grid")
    primary = passed and all(min(v["match"], v["choice"]) >= 15 for v in rows)
    return dict(primary_passed=primary,
                partner_passed=primary and all(v["partner"] >= 15 for v in rows),
                margins=margins, controls=report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("stage", choices=("fit", "eval"))
    args = parser.parse_args()
    fit = args.root / "fit"
    if args.stage == "fit":
        predictive_fit.run_fit(
            fit, train_seed_start=606000, train_seed_end=606511, world=mixed_world,
        )
    else:
        scores = predictive_eval.evaluate_fit(
            fit, args.root / "eval", test_seeds=tuple(range(607000, 607032)),
            world=mixed_world,
        )
        result = decision(scores, mixed_controls.load_audit(args.root))
        with (args.root / "eval" / "decision.json").open("x") as out:
            json.dump(result, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
