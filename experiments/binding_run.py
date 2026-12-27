"""Offline MiniLM routing screen. Keep the audit tensors local."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)

    from experiments import binding_cases, binding_head, binding_score
    from jepa_play.teachers import TEACHERS, _load_minilm, _minilm_tokens

    model, tokenizer = _load_minilm()
    cases = binding_cases.build(lambda text: _minilm_tokens(tokenizer, text))
    data = binding_head.measure(model, cases["ids"])
    report = binding_score.score(data, cases["labels"])
    report["teacher"] = TEACHERS["minilm"]
    np.savez(out / "audit.npz", ids=cases["ids"], labels=cases["labels"], **data)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
