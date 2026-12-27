import jax
import pytest
from experiments import live_stream, memory_fit, memory_world, stream_replay
from jepa_play import policy_step


def test_replay_checks_actions_and_tiles(tmp_path):
    p = memory_fit.init_memory_params(1402)
    w = memory_world.make_world(1402, 1, 0, 0, "offline_complete")
    r = live_stream.episode(p, w, 0, step_fn=jax.jit(policy_step.step))
    cases = [("dev", "memory", (1402, 1, 0, 0, "offline_complete"), w, r["actions"])]
    report = stream_replay.replay({"dev": p}, cases, tmp_path / "out", episode=live_stream.episode)
    assert report["blocked_controls"] == 1
    with pytest.raises(ValueError):
        stream_replay.verify(r, 0, [], False)
    r["segments"][0]["digest"] = "forged"
    with pytest.raises(ValueError):
        stream_replay.verify(r, 0, r["actions"], False)
