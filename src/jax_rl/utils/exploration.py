"""Count-based and uncertainty-based tabular exploration utilities.

These stateless functions accept one state's action values and work with JIT
and vmap. The uncertainty propagation rule is the experiment 8e heuristic; it
is neither a posterior variance nor a theoretical uncertainty Bellman bound.
"""

import jax
import jax.numpy as jnp


def local_ucb_action(key, q_values, counts, coefficient=1.0, *, clock="log1p"):
    """Sample uniformly among maximizers of a local UCB score.

    Unvisited actions take precedence, with ties broken uniformly. For visited
    actions the bonus is coefficient * sqrt(log(1 + sum(counts)) / counts[a]).
    Counts refer only to the current state and must be nonnegative. The default
    clock is ``log1p``; ``clock="log_max"`` uses log(max(sum(counts), 1)),
    matching the Series 10 experiments. The clock is a static option under JIT.
    """
    counts = jnp.asarray(counts)
    if clock == "log1p":
        log_clock = jnp.log1p(jnp.sum(counts))
    elif clock == "log_max":
        log_clock = jnp.log(jnp.maximum(jnp.sum(counts), 1))
    else:
        raise ValueError("clock must be 'log1p' or 'log_max'")
    bonus = coefficient * jnp.sqrt(log_clock / jnp.maximum(counts, 1))
    scores = jnp.where(counts == 0, jnp.inf, q_values + bonus)
    winners = scores == jnp.max(scores)
    return jax.random.choice(key, q_values.shape[0], p=winners / jnp.sum(winners))


def gaussian_thompson_action(key, q_values, uncertainty, beta=1.0, *, random_ties=False):
    """Select argmax(Q + beta * sqrt(uncertainty) * Z), with independent Z.

    Uncertainty is a nonnegative variance-like proxy, not necessarily a
    posterior variance. Negative inputs are clipped to zero. By default ties
    use the first maximum and the input key generates the noise, as before.
    With ``random_ties=True``, split the key for noise and uniform tie-breaking;
    this option is static under JIT.
    """
    q_values = jnp.asarray(q_values)
    if random_ties:
        noise_key, tie_key = jax.random.split(key)
    else:
        noise_key = key
    noise = jax.random.normal(noise_key, q_values.shape, dtype=q_values.dtype)
    scores = q_values + beta * jnp.sqrt(jnp.maximum(uncertainty, 0.0)) * noise
    if random_ties:
        winners = scores == jnp.max(scores)
        return jax.random.choice(tie_key, scores.size, p=winners / jnp.sum(winners))
    return jnp.argmax(scores)


def uncertainty_ucb_action(key, q_values, uncertainty, beta=1.0):
    """Select among maxima of Q + beta * sqrt(uncertainty), breaking ties uniformly.

    The nonnegative uncertainty is a variance-like proxy, not necessarily a
    calibrated confidence bound. Negative values are clipped to zero. A split
    key is used for tie-breaking, matching the randomized selector's key layout.
    """
    q_values = jnp.asarray(q_values)
    _, tie_key = jax.random.split(key)
    scores = q_values + beta * jnp.sqrt(jnp.maximum(uncertainty, 0.0))
    winners = scores == jnp.max(scores)
    return jax.random.choice(tie_key, scores.size, p=winners / jnp.sum(winners))


def blend_successor_uncertainty(current, successor_uncertainty, rate, *, update=True):
    """Blend a selected successor's uncertainty into the current proxy.

    Returns ``(1-rate)*current + rate*successor_uncertainty`` when ``update``
    is true, otherwise returns ``current``. The caller chooses the successor,
    count timing, initialization, discounting and terminal mask. This is a
    heuristic and is not a certified uncertainty Bellman bound.
    """
    return jnp.where(update, (1 - rate) * current + rate * successor_uncertainty, current)


def count_uncertainty(counts, prior_uncertainty=4.0):
    """Return the experiment's count-based proxy, prior_uncertainty / (N + 1)."""
    return prior_uncertainty / (jnp.asarray(counts) + 1.0)


def propagated_uncertainty(
    count, successor_uncertainty, terminated, *, gamma=0.99, prior_uncertainty=4.0,
    reward_noise_var=1.0, eta=0.05,
):
    """Compute the experiment 8e propagated-uncertainty exploration heuristic.

    `count` is the visit count *after* the current transition. The caller
    chooses the successor action and its uncertainty before applying this
    update. Terminal transitions use zero successor uncertainty. The rule is
    (1-eta) * prior/(count+1) + eta * (reward_noise_var + gamma**2 * child).
    It blends local and successor proxies; it is not a UBE variance bound and
    does not account for epistemic uncertainty in transition probabilities.
    """
    child = jnp.where(terminated, 0.0, successor_uncertainty)
    return (1.0 - eta) * count_uncertainty(count, prior_uncertainty) + eta * (
        reward_noise_var + gamma**2 * child
    )
