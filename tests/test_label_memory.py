import threading

import numpy as np

from demos.label_memory import page, replay


def test_label_visuals_keep_up_without_blocking_text():
    done = threading.Event()
    lines = []

    def render(product):
        assert done.wait(timeout=5)
        return np.zeros((2, 2, 3), dtype=np.uint8)

    def emit(line):
        lines.append(line)
        if len(lines) == 4:
            done.set()

    records, tiles = replay(dict(gate_w=np.ones(32), gate_b=-.9), "<cue>",
                            [("<cue>", "A"), ("<cue>", "B")], ["A", "B"], emit, render)
    assert [r[0] for r in records] == ["SAVE", "SAVE", "ABSTAIN", "RETURN"]
    html = page("<cue>", records, tiles)
    assert "<cue>" not in html and "&lt;cue&gt;" in html
    assert html.count("<svg") == len(lines) == 4
    assert all(t.digest in html for t in tiles)
