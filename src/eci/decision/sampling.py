import jax
import jax.numpy as jnp
from jax.typing import ArrayLike


def sample_choice(
    key: ArrayLike, candidate_utilities: ArrayLike
) -> tuple[jax.Array, jax.Array]:
    """Sample a vote per agent using softmax probabilities.

    Parameters
    ----------
    key : ArrayLike
        JAX PRNG key used for sampling.
    candidate_utilities : ArrayLike
        Candidate scores (logits) for each agent and candidate.

    Returns
    -------
    vote : jax.Array
        Sampled candidate index for each agent.
    softmax_probs : jax.Array
        Probability of voting for each candidate, for each agent.
    """
    candidate_utilities = jnp.asarray(candidate_utilities)
    softmax_probs = jax.nn.softmax(candidate_utilities, axis=1)
    vote = jax.random.categorical(key, candidate_utilities, axis=1)
    return vote, softmax_probs


def sample_from_utilities(
    utilities: ArrayLike,
    key: ArrayLike,
    mask: ArrayLike | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Sample one vote per agent from utilities, optionally applying a mask.

    Parameters
    ----------
    utilities : ArrayLike
        Candidate scores (logits) for each agent and candidate.
    key : ArrayLike
        JAX PRNG key used for sampling.
    mask : ArrayLike, optional
        Boolean mask shared by all agents. True includes the candidate;
        False excludes it. If None, all candidates are included.

    Returns
    -------
    vote : jax.Array
        Sampled candidate index for each agent.
    softmax_probs : jax.Array
        Probability of voting for each candidate, for each agent.
    utilities : ArrayLike
        Candidate scores after masking and before softmax.
    next_key : jax.Array
        PRNG key for subsequent random operations.
    """
    utilities = jnp.asarray(utilities)
    if mask is not None:
        utilities = jnp.where(mask, utilities, -jnp.inf)
    sample_key, next_key = jax.random.split(key)
    vote, softmax_probs = sample_choice(sample_key, utilities)
    return vote, softmax_probs, utilities, next_key
