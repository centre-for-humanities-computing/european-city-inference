from typing import TypeAlias, TypedDict

import jax


class GaussianParameters(TypedDict):
    """Mean and precision arrays describing Gaussian distributions.

    Attributes
    ----------
    mean : jax.Array
        Mean for each entity and Gaussian dimension.
    precision : jax.Array
        Positive inverse variance corresponding to each mean.
    """

    mean: jax.Array
    precision: jax.Array


class ElectionData(TypedDict):
    """Belief, preference, and candidate distributions used in an election.

    Attributes
    ----------
    beliefs : GaussianParameters
        Belief means and precisions for each agent and dimension.
    preferences : GaussianParameters
        Preference means and precisions for each agent and dimension.
    candidates : GaussianParameters
        Means and precisions for each candidate and dimension.
    """

    beliefs: GaussianParameters
    preferences: GaussianParameters
    candidates: GaussianParameters


ResponseResult: TypeAlias = tuple[
    jax.Array,  # Sampled votes.
    jax.Array,  # Voting probabilities.
    jax.Array,  # Utilities after masking.
    jax.Array,  # Next PRNG key.
]
"""Sampled votes, probabilities, candidate utilities, and the next PRNG key."""
