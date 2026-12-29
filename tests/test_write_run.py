import json

import pytest

from experiments.write_run import REQUIRED, combine


def test_all_panels_required(tmp_path):
    with pytest.raises(FileNotFoundError):
        combine(tmp_path)
    for name in REQUIRED:
        panel = tmp_path / name
        panel.mkdir()
        (panel / "report.json").write_text(json.dumps({"failed": []}))
    assert combine(tmp_path)["passed"]
    (tmp_path / "exact" / "report.json").write_text(json.dumps({"failed": ["13/3"]}))
    assert not combine(tmp_path)["passed"]
