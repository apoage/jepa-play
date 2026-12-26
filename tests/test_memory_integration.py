import jax.numpy as jnp

from experiments.memory_integration import legacy, stream_case
from experiments.memory_world import make_world
from jepa_play import read_action, recurrent


def test_read_is_never_masked_and_timeout_streams():
    params = read_action.upgrade(recurrent.init_params(1402, kind="glorot"))
    params["read_b"] = jnp.array([100.0], dtype=jnp.float32)
    report = legacy(params, 1402, 2)
    assert report["all_eight"] == 0
    assert len(report["rows"][0]) == 8
    assert all(row["actions"] == [read_action.READ] for row in report["rows"][0])
    result = stream_case(params, make_world(1402, 1, 0, 0, "clean"), 7)
    assert result["tiles"] == 10
    assert result["actions"] == [read_action.READ] * 10
    assert len(result["digests"]) == 10
    for i, record in enumerate(result["digests"]):
        assert (record["query_id"], record["segment_index"]) == (7, i)
        assert len(bytes.fromhex(record["digest"])) == 8
