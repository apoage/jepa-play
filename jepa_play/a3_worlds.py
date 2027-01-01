"""Environment primitives and the restricted A3 predictor input boundary.

Panel generation and sealing live in jepa_play.a3_panels.
"""

import numpy as np


def graph_adjacency():
    """Materialize the environment's twelve color permutations independently."""
    nodes = np.arange(8, dtype=np.int64)
    rows = [(nodes + n) % 8 for n in (1, 2, 3)]
    rows.extend((7 - nodes, (3 * nodes + 1) % 8, (5 * nodes + 2) % 8))
    for first in (0, 2, 4, 6):
        row = nodes.copy()
        row[first], row[first + 1] = first + 1, first
        rows.append(row)
    rows.append(((nodes * 2) % 8) + nodes // 4)
    rows.append(nodes // 2 + (nodes % 2) * 4)
    return np.stack(rows)


def predictor_inputs(starts, programs):
    """Return only one-hot starts and integer programs; never execute transitions."""
    starts = np.asarray(starts)
    programs = np.asarray(programs)
    if starts.ndim != 1 or programs.ndim != 2 or len(starts) != len(programs):
        raise ValueError("expected one start and one color sequence per row")
    if starts.dtype.kind not in 'iu' or programs.dtype.kind not in 'iu':
        raise ValueError("starts and colors must be integers")
    if np.any((starts < 0) | (starts >= 8)) or np.any((programs < 0) | (programs >= 12)):
        raise ValueError("start or color outside its vocabulary")
    return {"start": np.eye(8, dtype=np.float32)[starts],
            "colors": programs.astype(np.int32, copy=True)}


def query_inputs(query):
    """Project a host query onto the only two predictor arrays."""
    return predictor_inputs(query['starts'], query['programs'])


def audit_inputs(query, arrays):
    """Check against the original legitimate rows, not just array names."""
    expected = {'start': np.eye(8, dtype=np.float32)[query['starts']],
                'colors': np.asarray(query['programs'], dtype=np.int32)}
    if arrays.keys() != expected.keys():
        raise ValueError('unexpected predictor fields')
    for key, ref in expected.items():
        value = arrays[key]
        if (type(value) is not np.ndarray or value.dtype != ref.dtype
                or value.shape != ref.shape or value.tobytes() != ref.tobytes()):
            raise ValueError(f'contaminated predictor array: {key}')
