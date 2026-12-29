"""Unit tests for the offline one-register label-stream comparator (J775)."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from experiments.label_stream import DIM, Register, vector


def _reference_vector(text: str) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")
    v = np.random.default_rng(seed).standard_normal(DIM).astype(np.float64)
    return (v / np.linalg.norm(v)).astype(np.float32)


def test_vector_determinism_identity_and_unit_norm():
    a = vector("alpha")
    b = vector("alpha")
    assert a.dtype == np.float32
    assert a.shape == (DIM,)
    assert np.array_equal(a, b)
    assert np.array_equal(a, _reference_vector("alpha"))
    assert np.isclose(float(np.linalg.norm(a.astype(np.float64))), 1.0, atol=1e-6)


def test_vector_case_and_whitespace_sensitivity():
    base = vector("Foo")
    assert not np.array_equal(base, vector("foo"))
    assert not np.array_equal(base, vector(" Foo"))
    assert not np.array_equal(base, vector("Foo "))
    assert not np.array_equal(vector("new_unseen_label_12345"), base)


def test_register_validates_params_strictly():
    w = np.zeros(DIM, dtype=np.float32)
    b = np.float32(0.0)
    with pytest.raises(ValueError, match="only"):
        Register({"gate_w": w, "gate_b": b, "extra": w}, "cue")
    with pytest.raises(ValueError, match="only"):
        Register({"gate_w": w}, "cue")
    with pytest.raises(ValueError, match="shape"):
        Register({"gate_w": np.zeros(DIM - 1, dtype=np.float32), "gate_b": b}, "cue")
    with pytest.raises(ValueError, match="scalar"):
        Register({"gate_w": w, "gate_b": np.array([0.0], dtype=np.float32)}, "cue")
    bad_w = w.copy()
    bad_w[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        Register({"gate_w": bad_w, "gate_b": b}, "cue")
    with pytest.raises(ValueError, match="finite"):
        Register({"gate_w": w, "gate_b": np.inf}, "cue")


def test_initial_state_zero_and_no_empty_veto():
    reg = Register({"gate_w": np.zeros(DIM, dtype=np.float32), "gate_b": np.float32(0.5)}, "cue")
    assert np.array_equal(reg.snapshot(), np.zeros(DIM, dtype=np.float32))
    flag, prod, logit = reg.read("anything")
    assert flag is True
    assert logit == pytest.approx(0.5)
    assert np.array_equal(prod, np.zeros(DIM, dtype=np.float32))


def test_skip_and_tie_do_not_overwrite():
    cue = "CUE"
    key = "KEY"
    # Gate orthogonal to key * cue, with bias exactly 0.0 -> tie does not write.
    reg_tie = Register({"gate_w": np.zeros(DIM, dtype=np.float32), "gate_b": np.float32(0.0)}, cue)
    flag, prod, logit = reg_tie.write(key, "VAL")
    assert flag is False
    assert logit == 0.0
    assert np.array_equal(prod, vector(key) * vector(cue))
    assert np.array_equal(reg_tie.snapshot(), np.zeros(DIM, dtype=np.float32))


def test_early_overwrite_non_mutating_read_and_snapshots():
    cue = "C"
    reg = Register({"gate_w": np.zeros(DIM, dtype=np.float32), "gate_b": np.float32(1.0)}, cue)

    w1, p1, _ = reg.write("k1", "v1")
    assert w1 is True
    snap1 = reg.snapshot()
    assert np.array_equal(snap1, vector("v1"))

    # Mutating returned copies does not affect internal register state.
    p1[:] = 999.0
    snap1[:] = -999.0
    assert np.array_equal(reg.snapshot(), vector("v1"))

    # Second write overwrites first.
    w2, _, _ = reg.write("k2", "v2")
    assert w2 is True
    assert np.array_equal(reg.snapshot(), vector("v2"))

    # Read does not mutate register state.
    r_flag, r_prod, r_logit = reg.read("q")
    assert r_flag is True
    assert r_logit == pytest.approx(1.0)
    assert np.array_equal(r_prod, vector("v2") * vector("q"))
    r_prod[:] = 123.0
    assert np.array_equal(reg.snapshot(), vector("v2"))


def test_no_future_input_prefix_invariance():
    params = {"gate_w": vector("weights"), "gate_b": np.float32(0.0)}
    reg_short = Register(params, "cue")
    reg_long = Register(params, "cue")

    events = [("write", "k1", "v1"), ("read", "q1", None)]
    out_short = []
    for op, a, b in events:
        out_short.append(reg_short.write(a, b) if op == "write" else reg_short.read(a))

    out_long = []
    for op, a, b in events + [("write", "future_k", "future_v"), ("read", "future_q", None)]:
        out_long.append(reg_long.write(a, b) if op == "write" else reg_long.read(a))

    for (f1, p1, l1), (f2, p2, l2) in zip(out_short, out_long[: len(out_short)]):
        assert f1 == f2
        assert l1 == l2
        assert np.array_equal(p1, p2)
