import jax
import jax.numpy as jnp
import pytest

from jax_rl.td.q_learning import symmetric_double_max


def test_cross_selection_uses_opposite_partition():
    # q1 chooses action 0 (value 1 in q2); q2 chooses action 1 (value 2 in q1).
    assert jnp.isclose(symmetric_double_max(jnp.array([4., 2.]), jnp.array([1., 3.])), 1.5)


def test_identical_and_single_action_inputs():
    assert jnp.isclose(symmetric_double_max(jnp.array([-3., 2.]), jnp.array([-3., 2.])), 2.)
    assert jnp.isclose(symmetric_double_max(jnp.array([3]), jnp.array([4])), 3.5)


def test_ties_choose_first_and_swap_is_symmetric():
    q1 = jnp.array([5., 5., 1.])
    q2 = jnp.array([1., 2., 2.])
    assert jnp.isclose(symmetric_double_max(q1, q2), 3.)
    assert jnp.isclose(symmetric_double_max(q2, q1), 3.)


def test_jit_and_vmap():
    q1 = jnp.array([[4., 2.], [1., 2.]])
    q2 = jnp.array([[1., 3.], [5., 0.]])
    estimate = jax.jit(jax.vmap(symmetric_double_max))(q1, q2)
    assert jnp.allclose(estimate, jnp.array([1.5, 0.5]))


@pytest.mark.parametrize('q1,q2', [([], []), ([1], [1, 2]), ([[1, 2]], [[1, 2]])])
def test_rejects_empty_or_incompatible_shapes(q1, q2):
    with pytest.raises(ValueError, match='nonempty 1D arrays'):
        symmetric_double_max(q1, q2)
