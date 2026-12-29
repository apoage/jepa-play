import pytest

from experiments.form_split import split


def test_disjoint_forms_and_whole_rows():
    pieces = {str(i): [[2*i], [2*i+1]] for i in range(160)}
    pieces["held"] = [[333], [1]]
    pieces["1"] = [[2], [2]]
    pieces["2"] = [[4], [333]]
    rows = [[str(i+j) for j in range(4)] for i in range(0, 160, 4)]
    result = split(pieces, rows, ["held"])
    assert result == split(pieces, rows, ["held"])
    assert len(result["fit"]) == 64 and len(result["dev"]) == 16
    fit = {int(w)//4 for w in result["fit"]}
    assert fit.isdisjoint(int(w)//4 for w in result["dev"])
    assert set(result["fit"] + result["dev"]).isdisjoint({"0", "1", "2"})
    with pytest.raises(ValueError, match="Insufficient"):
        split(pieces, rows[:4], ["held"])
