"""Analytic structured initialization for the 65-parameter sensor network.

Derivation (single sensor, features x = [log(max(1e-6, d2)), float(here)]):
  Small regime: d2 <= 0.01  => x0 <= log(0.01) ~= -4.60517
  Far regime:   d2 >= 0.16  => x0 >= log(0.16) ~= -1.83258
  Unidentifiable gap: 0.01 < d2 < 0.16 (no sign/margin guarantee).

  Log-space midpoint and half-gap:
    m = 0.5 * (log(0.01) + log(0.16)) = log(0.04) ~= -3.21888
    delta = 0.5 * (log(0.16) - log(0.01)) = log(4) ~= 1.38629

  Over the domain x0 in [log(1e-6), log(100)], |x0 - m| <= 10.60.
  With slope k = 2.0 and gate c = 30.0 (> 2.0 * 10.60 + 8.8), two tanh units
  form gated half-space detectors for the two address values:
    h0 = tanh(k * (m - x0) - c * x1)
       - x1 = 0: h0 >= +tanh(k * delta) in small, <= -tanh(k * delta) in far.
       - x1 = 1: h0 ~= -1 everywhere on [log(1e-6), log(100)].
    h1 = tanh(k * (x0 - m) + c * x1 - c)
       - x1 = 1: h1 >= +tanh(k * delta) in far, <= -tanh(k * delta) in small.
       - x1 = 0: h1 ~= -1 everywhere on [log(1e-6), log(100)].

  Combining with amplitude A = 4.0 and bias b2 = A:
    logit = A * (h0 + h1 + 1)
    - (small, x1=0) -> ~= +A (+3.97)
    - (far,   x1=0) -> ~= -A (-3.97)
    - (small, x1=1) -> ~= -A (-3.97)
    - (far,   x1=1) -> ~= +A (+3.97)

  Because max(a, b) + b2 == max(a + b2, b + b2), the existing max pooling
  over two readings in experiments/route_sensor.py fires iff either reading
  exhibits a discrepancy (small XOR same address). All remaining 14 hidden
  units are initialized to zero, preserving the exact 65-parameter layout
  and keeping every gradient finite and differentiable.
"""
import math

import jax.numpy as jnp

SMALL_D2_MAX = 0.01
FAR_D2_MIN = 0.16
LOG_FLOOR = 1e-6
LOG_CEIL = 100.0
SLOPE_K = 2.0
GATE_C = 30.0
AMP_A = 4.0


def params():
    """Return the exact 65-value float32 parameter dict for route_sensor."""
    m = 0.5 * (math.log(SMALL_D2_MAX) + math.log(FAR_D2_MIN))
    w1 = jnp.zeros((2, 16), dtype=jnp.float32)
    b1 = jnp.zeros((16,), dtype=jnp.float32)
    w2 = jnp.zeros((16, 1), dtype=jnp.float32)
    b2 = jnp.asarray(AMP_A, dtype=jnp.float32)

    # Unit 0: fires when here == 0 and d2 is small.
    w1 = w1.at[:, 0].set(jnp.array([-SLOPE_K, -GATE_C], dtype=jnp.float32))
    b1 = b1.at[0].set(jnp.float32(SLOPE_K * m))

    # Unit 1: fires when here == 1 and d2 is far.
    w1 = w1.at[:, 1].set(jnp.array([SLOPE_K, GATE_C], dtype=jnp.float32))
    b1 = b1.at[1].set(jnp.float32(-SLOPE_K * m - GATE_C))

    w2 = w2.at[0, 0].set(jnp.float32(AMP_A))
    w2 = w2.at[1, 0].set(jnp.float32(AMP_A))

    return {'w1': w1, 'b1': b1, 'w2': w2, 'b2': b2}


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    import numpy as np

    parser = argparse.ArgumentParser(description="Write the untrained sensor initialization")
    parser.add_argument("output", type=Path)
    with parser.parse_args().output.open("xb") as stream:
        np.savez(stream, **params())
