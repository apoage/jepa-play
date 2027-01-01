"""JXW | A4b | build | Restrict the joint predictor to supplied routes.

This boundary validates already presented candidates; it does not calculate
transitions, construct menus, inspect goals, or expose evaluator records.
"""

import numpy as np


def predictor_inputs(*, starts, colors):
    """Copy int32 start IDs [2,8] and visible colors [2,8,L]."""
    if type(starts) is not np.ndarray or starts.dtype != np.int32 or starts.shape != (2, 8):
        raise ValueError('starts must be int32 [2,8]')
    if (type(colors) is not np.ndarray or colors.dtype != np.int32
            or colors.ndim != 3 or colors.shape[:2] != (2, 8) or colors.shape[2] < 1):
        raise ValueError('colors must be int32 [2,8,L], L >= 1')
    if np.any((starts < 0) | (starts >= 8)) or np.any((colors < 0) | (colors >= 12)):
        raise ValueError('start or color outside vocabulary')
    return {'starts': starts.copy(), 'colors': colors.copy()}
