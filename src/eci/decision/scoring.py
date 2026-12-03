"""Strategies for converting KL divergences into candidate scores.

See :mod:`eci.decision.types` for array dimensions and axis conventions.
"""

from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

_EPS = 1e-8


@runtime_checkable
class ScoringFn(Protocol):
    """Protocol for a candidate-utility scoring strategy.

    Implementations are pure functions that turn two KL gaps into
    per-agent, per-candidate utility scores.
    """

    def __call__(
        self,
        belief_gap: ArrayLike,
        pref_candidate_gap: ArrayLike,
    ) -> ArrayLike:
        """Score candidates from the two KL gaps.

        Parameters
        ----------
        belief_gap : ArrayLike
            Per-agent KL divergence ``KL(belief || preference)``.
        pref_candidate_gap : ArrayLike
            Per-agent, per-candidate KL divergence
            ``KL(candidate_policy || preference)``.

        Returns
        -------
        utilities : ArrayLike
            Higher = better candidate for that agent. Will be fed to softmax
            downstream.
        """
        ...


def score_normalized(belief_gap: ArrayLike, pref_candidate_gap: ArrayLike) -> jax.Array:
    r"""Score candidates as a fraction of current dissatisfaction (normalized)."""
    belief_gap = jnp.asarray(belief_gap)
    pref_candidate_gap = jnp.asarray(pref_candidate_gap)
    safe = belief_gap[:, jnp.newaxis] + _EPS
    return (safe - pref_candidate_gap) / safe


def score_absolute(belief_gap: ArrayLike, pref_candidate_gap: ArrayLike) -> jax.Array:
    r"""Absolute score — raw reduction of dissatisfaction."""
    belief_gap = jnp.asarray(belief_gap)
    pref_candidate_gap = jnp.asarray(pref_candidate_gap)
    return belief_gap[:, jnp.newaxis] - pref_candidate_gap


def score_inverted(belief_gap: ArrayLike, pref_candidate_gap: ArrayLike) -> jax.Array:
    r"""Inverted score — distance penalty (sign-flipped absolute)."""
    belief_gap = jnp.asarray(belief_gap)
    pref_candidate_gap = jnp.asarray(pref_candidate_gap)
    return pref_candidate_gap - belief_gap[:, jnp.newaxis]


def score_product(belief_gap: ArrayLike, pref_candidate_gap: ArrayLike) -> jax.Array:
    r"""Product score — dissatisfaction-weighted candidate distance."""
    belief_gap = jnp.asarray(belief_gap)
    pref_candidate_gap = jnp.asarray(pref_candidate_gap)
    return -belief_gap[:, jnp.newaxis] * pref_candidate_gap
