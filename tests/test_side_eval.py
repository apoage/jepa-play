import pytest
from experiments import memory_fit, side_eval


def test_dev_driver(tmp_path):
    result = side_eval.run({"dev": memory_fit.init_memory_params(1402)},
                           tmp_path / "rows.jsonl", old_seed=1402, memory_seed=2402, n=1)
    assert result["row_count"] == 56


def test_shared_inputs_checked_across_arms():
    row = dict(policy="dev", family="old", i=0, delay=1, side=1, arm="intact",
               h0=[0], hashes=["a"], r=None)
    with pytest.raises(ValueError, match="post-preview"):
        side_eval.validate_shared([row, dict(row, arm="reset", hashes=["b"])],
                                  {"dev": {"h0": [0]}})
