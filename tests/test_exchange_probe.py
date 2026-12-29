from collections import Counter, defaultdict
from hashlib import sha256

import pytest

from experiments import exchange_probe as ep


@pytest.mark.parametrize("split", ["calibration", "eval"])
def test_swap_answers_and_order(split):
    rows = ep._rows(split)
    assert len(set(ep.prompts(split))) == len(rows) == 128
    pairs = defaultdict(list)
    replies = []
    for text, pair, depth, items, moves, query, item in rows:
        # Locate the asked object, then follow it forward instead of shuffling all items.
        slot = items.index(item)
        assert len(moves) == depth
        for a, b in moves:
            if slot in (a, b):
                slot = a + b - slot
        answer = "YES" if slot == query else "NO"
        pairs[pair].append((Counter(text.split()), answer, text.split("Does ")[1]))
        replies.append(dict(prompt=sha256(text.encode()).hexdigest(), tokens="1"*64, answer=answer))
    assert len(pairs) == 64
    for a, b in pairs.values():
        assert a[0] == b[0] and a[1] != b[1] and a[2] == b[2]
    oracle = ep.score(split, replies)
    assert oracle["passed"] and oracle["correct"] == 128
    assert oracle["depths"][1]["ignore_moves"] == 16
    if split == "eval":
        assert oracle["depths"][2]["ignore_moves"] == 0
    assert not ep.score(split, [dict(r, answer="YES") for r in replies])["passed"]
    assert ep.score(split, [dict(r, answer=None) for r in replies])["invalid"] == 128
    for broken in (replies[1:], replies[::-1], [dict(replies[0], pair=0), *replies[1:]]):
        with pytest.raises(ValueError):
            ep.score(split, broken)
