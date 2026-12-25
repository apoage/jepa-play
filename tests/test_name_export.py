"""Contract tests for the offline pass. No model or network."""
import io
import json

import numpy as np
import pytest

from tools.ro02_harvest.embed_names import embed


class Stub:
    def __init__(self, rows):
        self.rows = rows
        self.bodies = []

    def open(self, request, timeout):
        self.bodies.append(json.loads(request.data))
        return io.BytesIO(json.dumps({"data": [{"embedding": row} for row in self.rows]}).encode())


def test_each_request_contains_only_one_name_and_an_identical_prefix():
    client = Stub([[1, 0]])
    for name in ("Rīga", "Latvia"):
        assert embed(client, "http://localhost", name).dtype == np.float32
    assert [b["input"] for b in client.bodies] == ["Name: Rīga\n", "Name: Latvia\n"]
    assert all(set(b) == {"input", "encoding_format", "model"} for b in client.bodies)


@pytest.mark.parametrize("rows", [[], [[0, 0]], [[float("nan"), 1]], [[1], [1]], [[[1]]]])
def test_bad_row_refused(rows):
    with pytest.raises(ValueError):
        embed(Stub(rows), "http://localhost", "City")


def test_relation_cue_manifest_does_not_depend_on_positive_city_order():
    from tools.ro02_harvest.cues import manifest, wrong_countries

    train = [["A","B","C","D"], ["E","F","G","H"]]
    test = [["I","J","K","L"], ["M","N","O","P"], ["Q","R","S","-"]]
    rows = manifest(train, test)
    assert rows == manifest(train[::-1], [[a, d, b, c] for a, c, b, d in test[:2]])
    assert len(rows) == 24 and rows == sorted(set(rows))
    assert wrong_countries(test) == {"I":"M", "M":"I"}
    client = Stub([[1, 0]])
    for text in rows:
        embed(client, "http://localhost", text, mode="pairs")
    assert [b["input"] for b in client.bodies] == rows
    assert all(text.endswith("\nAnswer:") for text in rows)
