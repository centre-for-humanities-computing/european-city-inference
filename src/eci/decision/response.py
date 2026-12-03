from typing import Protocol, runtime_checkable

import jax.numpy as jnp
from jax.scipy.stats import norm
from jax.typing import ArrayLike

from eci.decision.sampling import sample_from_utilities
from eci.decision.types import ElectionData, ResponseResult
from eci.decision.utilities import (
    compute_candidate_utilities,
    compute_expected_free_energy,
)


@runtime_checkable
class ResponseFunction(Protocol):
    """Interface defining the expected signature of response functions."""

    def __call__(
        self,
        data: ElectionData,
        key: ArrayLike,
        mask: ArrayLike | None = None,
    ) -> ResponseResult:
        """Sample one vote per agent.

        Parameters
        ----------
        data : ElectionData
            Election data containing beliefs, preferences, and candidates.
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
        candidate_utilities : jax.Array
            Candidate scores after masking and before softmax.
        next_key : jax.Array
            PRNG key for subsequent random operations.
        """
        ...


def response_function_kl(
    data: ElectionData,
    key: ArrayLike,
    mask: ArrayLike | None = None,
    *args,
    **kwargs,
) -> ResponseResult:
    """Sample one vote per agent using normalised KL-based utilities.

    Parameters
    ----------
    data : ElectionData
        Election data containing beliefs, preferences, and candidates,
        each with mean and precision arrays.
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
    candidate_utilities : jax.Array
        Normalised KL-based scores after masking and before softmax.
    next_key : jax.Array
        PRNG key for subsequent random operations.
    """
    utilities, _, _ = compute_candidate_utilities(data)
    return sample_from_utilities(utilities, key, mask)


def response_function_random(
    data: ElectionData,
    key: ArrayLike,
    mask: ArrayLike | None = None,
    *args,
    **kwargs,
) -> ResponseResult:
    """Sample one vote per agent from uniform distribution over candidates.

    Parameters
    ----------
    data : ElectionData
        Election data containing beliefs, preferences, and candidates,
        each with mean and precision arrays.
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
        Uniform voting probabilities over eligible candidates for each agent.
    candidate_utilities : jax.Array
        Candidate scores after masking and before softmax.
    next_key : jax.Array
        PRNG key for random operations.
    """
    n_agents = data["preferences"]["mean"].shape[0]
    n_candidates = data["candidates"]["mean"].shape[0]
    utilities = jnp.zeros((n_agents, n_candidates))
    return sample_from_utilities(utilities, key, mask)


def response_function_logpdf(
    data: ElectionData,
    key: ArrayLike,
    mask: ArrayLike | None = None,
    *args,
    **kwargs,
) -> ResponseResult:
    """Sample one vote per agent using Gaussian log-pdf under preferences.

    Parameters
    ----------
    data : ElectionData
        Election data containing beliefs, preferences, and candidates,
        each with mean and precision arrays.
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
    candidate_utilities : jax.Array
        Gaussian log-density scores summed across dimensions, after masking
        and before softmax.
    next_key : jax.Array
        PRNG key for subsequent random operations.
    """
    preference_means = data["preferences"]["mean"]
    preference_precisions = data["preferences"]["precision"]
    candidate_means = data["candidates"]["mean"]
    preference_scales = 1.0 / jnp.sqrt(preference_precisions)

    log_probability_per_dimension = norm.logpdf(
        candidate_means[None, :, :],
        loc=preference_means[:, None, :],
        scale=preference_scales[:, None, :],
    )
    utilities = jnp.sum(log_probability_per_dimension, axis=-1)
    return sample_from_utilities(utilities, key, mask)


def response_function_efe(
    data: ElectionData,
    key: ArrayLike,
    mask: ArrayLike | None = None,
    *args,
    gamma: float = 1.0,
    **kwargs,
) -> ResponseResult:
    r"""Sample one vote per agent by minimising **Expected Free Energy**.

    This is the active-inference / Bayesian-decision-theory response function.
    For each candidate the agent imagines the post-election world by fusing its
    current belief with the candidate's platform, then scores that world by its
    Expected Free Energy

    .. math::

        G(c) = H\!\left(q^c_\text{future},\, P\right)
             = D_{KL}\!\left(q^c_\text{future} \,\|\, P\right)
             + H\!\left(q^c_\text{future}\right),

    a *risk* term (KL to the preference) plus an *ambiguity* term (entropy of
    the future world), and votes with a precision-weighted softmax of -EFE,
    :math:`P(\text{vote}=c) \propto \exp(-\gamma\, G(c))`.

    Unlike the direct response functions, the belief enters through the fusion
    (so it changes *which* candidate is favoured, not merely the decisiveness),
    while the action precision ``gamma`` controls how sharply the agent commits
    to the lowest-EFE candidate.

    Parameters
    ----------
    data : ElectionData
        Election data containing beliefs, preferences, and candidates,
        each with mean and precision arrays.
    key : ArrayLike
        JAX PRNG key used for sampling.
    mask : ArrayLike, optional
        Boolean mask shared by all agents. True includes the candidate;
        False excludes it. If None, all candidates are included.
    gamma : float, optional
        Action precision (inverse softmax temperature), default 1.0.
        Larger values make the vote sharper; zero gives a uniform
        distribution over eligible candidates.

    Returns
    -------
    vote : jax.Array
        Sampled candidate index for each agent.
    softmax_probs : jax.Array
        Probability of voting for each candidate, for each agent.
    candidate_utilities : jax.Array
        Negative expected free energy scores (-gamma * G(c)), after masking
        and before softmax.
    next_key : jax.Array
        PRNG key for subsequent random operations.
    """
    free_energy = compute_expected_free_energy(
        data["beliefs"]["mean"],
        data["beliefs"]["precision"],
        data["preferences"]["mean"],
        data["preferences"]["precision"],
        data["candidates"]["mean"],
        data["candidates"]["precision"],
    )

    utilities = -gamma * free_energy
    return sample_from_utilities(utilities, key, mask)
