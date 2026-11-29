import jax
import jax.numpy as jnp
import pytest

from jax_rl.td.q_learning import interpolated_double_max, symmetric_double_max


def test_interpolation_endpoints_and_weight():
    pooled = jnp.array([3., 6.])
    q1 = jnp.array([4., 2.])
    q2 = jnp.array([1., 3.])
    assert jnp.isclose(interpolated_double_max(pooled, q1, q2, 0.), symmetric_double_max(q1, q2))
    assert jnp.isclose(interpolated_double_max(pooled, q1, q2, 1.), 6.)
    assert jnp.isclose(interpolated_double_max(pooled, q1, q2, .25), 2.625)


def test_jit_and_vmap_with_dynamic_coefficient():
    pooled = jnp.array([3., 6.])
    q1 = jnp.array([4., 2.])
    q2 = jnp.array([1., 3.])
    fn = jax.jit(jax.vmap(lambda w: interpolated_double_max(pooled, q1, q2, w)))
    assert jnp.allclose(fn(jnp.array([0., .25, 1.])), jnp.array([1.5, 2.625, 6.]))


@pytest.mark.parametrize('pooled,q1,q2', [([], [], []), ([1., 2.], [1.], [1.]), ([[1.]], [[1.]], [[1.]]), ([1.], [1.], [1., 2.])])
def test_invalid_shapes(pooled, q1, q2):
    with pytest.raises(ValueError):
        interpolated_double_max(pooled, q1, q2, .5)
