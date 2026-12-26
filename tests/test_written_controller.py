"""Structural freeze only. No episodes or forward calls."""
from pathlib import Path
import hashlib

import numpy as np

from experiments.recurrent_policy import param_fingerprint, validate_params
from experiments.written_controller import build_params


def test_original_construction_is_frozen():
    source = Path("experiments/written_controller.py").read_bytes()
    assert hashlib.sha256(source).hexdigest() == "fa905fe1e99a7216e871d057247d2e21e88a315b3d52b33bfda2b914be618810"
    params = build_params()
    validate_params(params)
    assert sum(value.size for value in params.values()) == 15694
    assert sum(np.count_nonzero(value) for value in params.values()) == 287
    digest = param_fingerprint(params)
    assert digest == "e2a692c6aa1ada666bf05577adb90d1e08c15e36a88f22431e6b27bfc1336bb4"
    assert param_fingerprint(build_params()) == digest
