"""Primitive checks only; these do not certify the A3 panels."""

import pytest

from experiments.register_v0 import LABELS as REGISTER_LABELS
from jepa_play.a3_register import LABELS, run, step


# Literal tables are independent of the interpreter's arithmetic implementation.
EDGES = (
    (1, 2, 3, 4, 5, 6, 7, 0),
    (2, 3, 4, 5, 6, 7, 0, 1),
    (3, 4, 5, 6, 7, 0, 1, 2),
    (7, 6, 5, 4, 3, 2, 1, 0),
    (1, 4, 7, 2, 5, 0, 3, 6),
    (2, 7, 4, 1, 6, 3, 0, 5),
    (1, 0, 2, 3, 4, 5, 6, 7),
    (0, 1, 3, 2, 4, 5, 6, 7),
    (0, 1, 2, 3, 5, 4, 6, 7),
    (0, 1, 2, 3, 4, 5, 7, 6),
    (0, 2, 4, 6, 1, 3, 5, 7),
    (0, 4, 1, 5, 2, 6, 3, 7),
)


def test_primitive_edges_and_labels():
    assert LABELS == REGISTER_LABELS
    for opcode, destinations in enumerate(EDGES):
        assert tuple(step(x, opcode) for x in range(8)) == destinations
        assert sorted(destinations) == list(range(8))


def test_composition_and_validation():
    for state in range(8):
        assert run(state, (10, 11)) == state
        assert run(state, ()) == state
    with pytest.raises(ValueError):
        step(8, 0)
    with pytest.raises(ValueError):
        step(0, 12)
    with pytest.raises(ValueError):
        run(-1, ())
