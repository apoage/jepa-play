"""The predictor sees plain strings while the local evaluator holds the pairing."""
from hashlib import sha256

import pytest

from experiments import donor_transport as transport


def test_independent_schedules():
    schedules = []
    for split in transport.ORDER:
        texts = transport.prompts(split)
        assert len(texts) == 128 and all(isinstance(t, str) and "item_" not in t for t in texts)
        schedules.append([i["item_id"] for i in transport._ordered(split)])
    assert schedules[0] != schedules[1]


def test_transport_rejects_reordering_metadata_and_missing_items():
    replies = [dict(prompt=sha256(p.encode()).hexdigest(), tokens="d"*64, answer=None)
               for p in transport.prompts("eval")]
    assert transport.score("eval", replies)["counts"]["n_invalid"] == 128
    for invalid in (replies[::-1], replies[1:], [dict(replies[0], pair=1), *replies[1:]],
                    [dict(replies[0], tokens=""), *replies[1:]]):
        with pytest.raises(ValueError):
            transport.score("eval", invalid)
