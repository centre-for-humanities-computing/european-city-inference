from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike


def kl_divergence(
    mean_belief: ArrayLike,
    precision_belief: ArrayLike,
    mean_pref: ArrayLike,
    precision_pref: ArrayLike,
) -> jax.Array:
    r"""KL divergence between two univariate Gaussians.

    Parameters
    ----------
    mean_belief, precision_belief :
        Parameters of the belief distribution :math:`q`.
    mean_pref, precision_pref :
        Parameters of the preference distribution :math:`p`.

    """
    mean_belief = jnp.asarray(mean_belief)
    precision_belief = jnp.asarray(precision_belief)
    mean_pref = jnp.asarray(mean_pref)
    precision_pref = jnp.asarray(precision_pref)
    return 0.5 * (
        jnp.log(precision_belief / precision_pref)
        + (precision_pref / precision_belief)
        + (precision_pref * (mean_belief - mean_pref) ** 2)
        - 1.0
    )


def cross_entropy(
    mean_belief: ArrayLike,
    precision_belief: ArrayLike,
    mean_pref: ArrayLike,
    precision_pref: ArrayLike,
) -> jax.Array:
    r"""Cross-entropy :math:`H(q, p)` between two univariate Gaussians.

    Parameters
    ----------
    mean_belief, precision_belief :
        Parameters of the belief distribution :math:`q`.
    mean_pref, precision_pref :
        Parameters of the preference distribution :math:`p`.

    Returns
    -------
    Element-wise cross-entropy.
    """
    mean_belief = jnp.asarray(mean_belief)
    precision_belief = jnp.asarray(precision_belief)
    mean_pref = jnp.asarray(mean_pref)
    precision_pref = jnp.asarray(precision_pref)
    return 0.5 * (
        jnp.log(2.0 * jnp.pi)
        - jnp.log(precision_pref)
        + (precision_pref / precision_belief)
        + (precision_pref * (mean_belief - mean_pref) ** 2)
    )
