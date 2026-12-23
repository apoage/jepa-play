"""SIGReg: push a batch of vectors towards a unit Gaussian, by looking at it along random directions.

Along each direction the Epps-Pulley statistic compares the batch with a unit Gaussian: 0 is a perfect match.

Scale: this is the mean over directions WITHOUT the batch-size factor, as in jepax and eb_jepa. The LeJEPA reference
multiplies by the batch size N, so  weight_here = N x weight_reference.

The statistic and its grid (20 points from -3 to 3) are those of `epps_pulley` in jepax (Apache-2.0). Written again here with
real numbers instead of complex ones; `tests/test_sigreg.py` compares the two.
"""
import jax
import jax.numpy as jnp


def epps_pulley(x):
    """One value per column of x [batch, columns]."""
    t = jnp.linspace(-3.0, 3.0, 20)
    gaussian = jnp.exp(-0.5 * t**2)
    angles = x[:, :, None] * t
    real, imaginary = jnp.cos(angles).mean(0), jnp.sin(angles).mean(0)  # [columns, points]
    distance = (real - gaussian) ** 2 + imaginary**2
    return jnp.trapezoid(gaussian * distance, t, axis=1)


def sigreg(vectors, key, directions=256):
    """vectors [batch, d] -> one number. New random directions for every key."""
    lines = jax.random.normal(key, (vectors.shape[1], directions))
    lines = lines / jnp.linalg.norm(lines, axis=0)
    return epps_pulley(vectors @ lines).mean()
