import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_rl.utils.exploration import (
    count_uncertainty,
    blend_successor_uncertainty,
    gaussian_thompson_action,
    local_ucb_action,
    propagated_uncertainty,
    uncertainty_ucb_action,
)


def test_ucb_prioritizes_unvisited_and_breaks_ties():
    q = jnp.array([1e6, -100.0, -200.0])
    n = jnp.array([1, 0, 0])
    keys = jax.random.split(jax.random.key(1), 200)
    actions = jax.jit(jax.vmap(lambda k: local_ucb_action(k, q, n)))(keys)
    assert set(np.asarray(actions).tolist()) == {1, 2}


def test_ucb_uses_local_counts_and_scores():
    action = local_ucb_action(jax.random.key(1), jnp.array([0.0, 1.0]), jnp.array([1, 100]), 2.0)
    assert int(action) == 0


def test_thompson_zero_uncertainty_and_jit_vmap():
    keys = jax.random.split(jax.random.key(2), 10)
    sample = jax.jit(jax.vmap(lambda k: gaussian_thompson_action(
        k, jnp.array([1.0, 3.0]), jnp.array([0.0, 0.0])
    )))(keys)
    assert np.all(np.asarray(sample) == 1)


def test_thompson_uses_scaled_independent_gaussian_scores():
    key = jax.random.key(41)
    q = jnp.array([-1.0, 2.0, 0.5])
    u = jnp.array([4.0, 0.25, 1.0])
    scores = q + 1.5 * jnp.sqrt(u) * jax.random.normal(key, q.shape)
    assert int(gaussian_thompson_action(key, q, u, 1.5)) == int(jnp.argmax(scores))


def test_propagated_uncertainty_terminal_and_nonterminal():
    update = jax.jit(propagated_uncertainty)
    assert np.isclose(float(count_uncertainty(3, 4.0)), 1.0)
    assert np.isclose(float(update(3, 2.0, False, gamma=0.9)), 0.95 + 0.05 * (1 + 0.81 * 2))
    assert np.isclose(float(update(3, 2.0, True, gamma=0.9)), 1.0)


def test_ucb_clock_variants_preserve_existing_default():
    key = jax.random.key(4)
    q = jnp.array([0.2, 0.0]); n = jnp.array([1, 100])
    assert int(local_ucb_action(key, q, n)) == int(local_ucb_action(key, q, n, clock='log1p'))
    sensitive_q = jnp.array([0., .325]); sensitive_n = jnp.array([1, 2])
    assert int(local_ucb_action(key, sensitive_q, sensitive_n)) == 0
    assert int(local_ucb_action(key, sensitive_q, sensitive_n, clock='log_max')) == 1
    for counts in (jnp.array([1, 2]), jnp.array([1, 100]), jnp.array([0, 3])):
        bonus = jnp.sqrt(jnp.log(jnp.maximum(counts.sum(), 1)) / jnp.maximum(counts, 1))
        scores = jnp.where(counts == 0, jnp.inf, q + bonus)
        winners = scores == scores.max()
        expected = jax.random.choice(key, q.size, p=winners / winners.sum())
        assert int(local_ucb_action(key, q, counts, clock='log_max')) == int(expected)
    with pytest.raises(ValueError):
        local_ucb_action(key, q, n, clock='invalid')


def test_uncertainty_selectors_split_keys_and_match_scores():
    q = jnp.array([0.1, -0.2, 0.3]); u = jnp.array([1., .5, 0.]); beta = .7
    keys = jax.random.split(jax.random.key(33), 100)
    def check(k):
        noise_key, tie_key = jax.random.split(k)
        scores = q + beta * jnp.sqrt(u) * jax.random.normal(noise_key, q.shape)
        winners = scores == scores.max()
        expected = jax.random.choice(tie_key, q.size, p=winners / winners.sum())
        return gaussian_thompson_action(k, q, u, beta, random_ties=True) == expected
    assert np.asarray(jax.jit(jax.vmap(check))(keys)).all()
    deterministic = jax.jit(jax.vmap(lambda k: uncertainty_ucb_action(k, q, u, beta)))(keys)
    assert np.all(np.asarray(deterministic) == 0)
    zeros = jnp.zeros(3)
    ties = jax.vmap(lambda k: uncertainty_ucb_action(k, zeros, zeros, 0.))(keys)
    assert set(np.asarray(ties).tolist()) == {0, 1, 2}
    random_ties = jax.vmap(lambda k: gaussian_thompson_action(k, zeros, zeros, 0., random_ties=True))(keys)
    np.testing.assert_array_equal(ties, random_ties)


def test_blend_selected_successor_and_mask_with_jit():
    f = jax.jit(lambda current, child, mask: blend_successor_uncertainty(current, child, .1, update=mask))
    assert np.isclose(float(f(1., .1, True)), .91)
    assert np.isclose(float(f(1., .1, False)), 1.)
    assert np.isclose(float(count_uncertainty(9, 1.)), .1)
