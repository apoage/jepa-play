import numpy as np
import pytest

from jepa_play.jx_adapter import predictor_inputs


def test_boundary_preserves_order_and_copies():
    starts = np.tile(np.arange(8, dtype=np.int32), (2, 1))[:, ::-1].copy()
    colors = np.arange(2 * 8 * 7, dtype=np.int32).reshape(2, 8, 7) % 12
    result = predictor_inputs(starts=starts, colors=colors)
    assert set(result) == {'starts', 'colors'}
    np.testing.assert_array_equal(result['starts'], starts)
    np.testing.assert_array_equal(result['colors'], colors)
    assert not np.shares_memory(result['starts'], starts)
    assert not np.shares_memory(result['colors'], colors)


@pytest.mark.parametrize('bad', ['extra', 'float', 'shape', 'start_range', 'color_range', 'empty'])
def test_boundary_rejects_leakage_and_invalid_inputs(bad):
    starts = np.zeros((2, 8), dtype=np.int32)
    colors = np.zeros((2, 8, 7), dtype=np.int32)
    extra = {}
    if bad == 'extra':
        extra['goal'] = 1
    elif bad == 'float':
        colors = colors.astype(np.float32)
    elif bad == 'shape':
        starts = starts[0]
    elif bad == 'start_range':
        starts[0, 0] = 8
    elif bad == 'color_range':
        colors[0, 0, 0] = 12
    else:
        colors = colors[:, :, :0]
    with pytest.raises((ValueError, TypeError)):
        predictor_inputs(starts=starts, colors=colors, **extra)
