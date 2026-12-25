import numpy as np

from experiments.relations import retrieve, summarize


def test_held_out_targets_cannot_change_own_scores():
    rng = np.random.default_rng(42)
    x, y, z, bank = rng.normal(size=(4, 6, 8)).astype("float32")
    before = retrieve(x, y, z, bank)
    # JAX may still be reading the original CPU buffers asynchronously.
    y, z = y.copy(), z.copy()
    y[0] *= -1
    z[0] *= -1
    after = retrieve(x, y, z, bank)
    for k in before:
        np.testing.assert_array_equal(before[k][0], after[k][0])
    assert not np.allclose(before["steered"][1], after["steered"][1])
    np.testing.assert_allclose(before["steered"][:, ::-1], before["wrong_relation"])


def test_ties_and_competing_city():
    groups = [["Italy", "Rome", "Italian", "Milan"]]
    result = summarize(np.array([[[1, 0, 1], [0, 1, 0]]]), groups, groups[0][1:])
    assert result["answers"]["Italy"] == [None, "Italian"]
    assert result["correct"] == 1 and result["beats_other_city"] == 0


def test_outer_country_cannot_change_its_gain():
    from experiments.relations import calibrate

    rng = np.random.default_rng(7)
    x, y, z = rng.normal(size=(3, 5, 8)).astype("float32")
    ids = np.arange(10).reshape(5, 2)
    owners = np.repeat(np.arange(5), 2)

    def gain():
        bank = np.stack([y, z], axis=1).reshape(10, 8)
        return float(calibrate(x, y, z, bank, ids, owners)[0])

    before = gain()
    x[0] *= -1
    y[0] *= -1
    z[0] *= -1
    assert gain() == before


def test_gate_uses_candidate_type_and_query_similarity():
    from experiments.transfer import score

    capitals = np.array([[1., 0, 0], [1., 0, .1]])
    adj = np.array([[0., 1, 0], [0., 1, .1]])
    bank = np.array([[0., 1, 1], [1., 0, -1], [1., 0, 1], [0., 1, -1]])
    x = np.array([[0., 0, 1], [0., 0, -1]])
    scores, _ = score(capitals, adj, capitals, adj, x, bank)
    np.testing.assert_array_equal(scores['routed'].argmax(-1), [[2, 0], [1, 3]])


def test_partial_rows_only_count_available_targets():
    from experiments.transfer import by_question

    groups = [["A", "B", "C", "D"], ["E", "F", "G", "-"]]
    values = np.array([[[1, 0, 0], [1, 0, 0]], [[0, 0, 0], [0, 0, 1]]])
    out = by_question({"raw": values}, groups, ["B", "D", "G"])
    for q in out.values():
        assert q["eligible"] == 1 and q["scores"]["raw"]["correct"] == 1
    assert out["capital"]["scores"]["raw"]["beats_other_city"] == 1
