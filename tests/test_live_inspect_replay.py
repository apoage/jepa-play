from threading import Event
import numpy as np
from experiments import inspect_missing as world
from experiments import live_inspect_replay as runner


class Fixture(world.Env):
    """Fixed missing-observation fixture, no real store needed for transport tests."""
    def reset(self):
        self.reads = self.scans = self.conflicts = np.zeros(self.n, int)
        return super().reset()


def test_reference_and_independent_grade():
    for mode in world.MODES:
        batch = world.build([11], [1, 2, 4], mode)
        trace = runner.replay(Fixture(batch), None)
        assert all(cell["won"] == [11] for cell in runner.grade(batch, mode, trace).values())


def test_all_text_precedes_render_release(monkeypatch):
    gate = Event()
    text = []
    batch = world.build([11], [4], "second")
    plan = world.expert(batch)["actions"]
    calls = iter(plan.T)

    def fake_step(params, h, obs, prev):
        return h + 1, np.eye(5)[next(calls)]

    def render(h):
        assert gate.wait(3), "text blocked by renderer"
        return np.full((2, 2, 3), h[0], np.uint8)

    def write(segment):
        text.append(segment)
        if segment.action == 4:
            gate.set()

    monkeypatch.setattr(runner.inspect_core, "step", fake_step)
    tiles = runner.stream(Fixture(batch), {}, write, render)
    assert text[-1].is_unknown and text[-1].action == 4
    assert [(t.query_id, t.segment_index) for t in tiles] == [(s.query_id, s.segment_index) for s in text]
    assert [int(t.rgb[0, 0, 0]) for t in tiles] == list(range(1, len(text) + 1))
