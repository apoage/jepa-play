import json
import shutil

from experiments import memory_fit, unified_eval


def test_identical_arms_have_no_gain(tmp_path):
    policies = {"rotated_2901": memory_fit.init_memory_params(1402)}
    kw = dict(seed=1402, n=1, memory_seeds=(1402,))
    unified_eval.run(policies, tmp_path / "baseline", **kw)
    shutil.copytree(tmp_path / "baseline", tmp_path / "unified")
    report = unified_eval.score(tmp_path, policies=tuple(policies), **kw)
    json.dumps(report, allow_nan=False)
    assert not report["passed"]
    assert report["paired_memory"]["net"] == 0
    assert all(v["gain"] == 0 for v in report["comparisons"]["rotated_2901"].values())
