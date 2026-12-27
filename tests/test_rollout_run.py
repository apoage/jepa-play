import json
import shutil

from experiments import memory_fit, rollout_run, rollout_score


def test_identical_dev_arms(tmp_path):
    policies = {"rotated_2901": memory_fit.init_memory_params(1402)}
    base = tmp_path / "baseline"
    rollout_run.evaluate(policies, base, n=1, seed=1402, memory_seeds=(1402,))
    for arm in ("double", "rollout"):
        shutil.copytree(base, tmp_path / arm)
    result = rollout_score.score_directory(
        tmp_path, n=1, seed=1402, memory_seeds=(1402,), policies=tuple(policies)
    )
    json.dumps(result, allow_nan=False)
    assert result["prerequisites"]["passed"]
    assert result["decision"] == "inconclusive"
