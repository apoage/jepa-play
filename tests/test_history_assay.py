"""Reproduce the exact J517–518 analytical controls on all splits."""
from experiments.evidence_history import cases
from experiments.history_bounds import bounds


def test_history_assay():
    for split, n, price, last, history in [
        ("train", 12, 1/24, 1/48, 1/48),
        ("unseen_order", 16, 1/32, 1/32, 1/32),
        ("unseen_price", 28, 1/56, 1/56, 9/224),
    ]:
        rows = cases(split)
        assert len(rows) == n
        assert bounds(rows) == dict(count=0, price=price, last_frame=price,
                                    last_token_price=last, history=history)
