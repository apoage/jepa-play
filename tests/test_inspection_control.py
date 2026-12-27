"""DEV mock tests for J528 inspection control (prices 1/2 and 1/4 only)."""

from fractions import Fraction

from experiments.inspection_control import (
    ABSTAIN,
    COST,
    INSPECT_0,
    READ,
    attainable_triples,
    best,
    best_fixed_depth,
)


def test_attainable_triples_leaf_and_root():
    # At depth 4, only ABSTAIN (0, 0, 0) and READ (known_pos, 1, 0) are possible.
    assert attainable_triples((0, 0, 0, 0)) == frozenset({(0, 0, 0), (0, 1, 0)})
    assert attainable_triples((1, 0, 1, 0)) == frozenset({(0, 0, 0), (2, 1, 0)})
    assert attainable_triples((1, 1, 1, 1)) == frozenset({(0, 0, 0), (4, 1, 0)})

    # Root must include always-ABSTAIN (0, 0, 0) and always-READ (32, 16, 0).
    root = attainable_triples()
    assert (0, 0, 0) in root
    assert (32, 16, 0) in root
    assert len(root) > 2


def test_agreement_on_dev_prices():
    from experiments.inspection_oracle import optimal, fixed
    from experiments.inspection_audit import audit
    for p in (0.25, 0.5):
        assert best(p) == optimal((), p)[0] == audit(p)["value"]
        for d in range(5):
            assert best_fixed_depth(d, p) == fixed(d, p)
