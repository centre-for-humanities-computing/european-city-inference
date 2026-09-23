import jax.numpy as jnp
from jax.typing import ArrayLike

from eci.decision.scoring import ScoringFn, score_normalized
from eci.decision.types import ElectionData
from eci.utils import cross_entropy, kl_divergence


def _compute_expected_future_belief(
    beliefs_mean: jnp.ndarray,
    beliefs_precision: jnp.ndarray,
    policy_mean: jnp.ndarray,
    policy_precision: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute expected post-election beliefs for every voter–policy pair."""
    # Insert axes to compare every voter with every policy.
    beliefs_mean = beliefs_mean[:, None, :]
    beliefs_precision = beliefs_precision[:, None, :]
    policy_mean = policy_mean[None, :, :]
    policy_precision = policy_precision[None, :, :]

    future_precision = beliefs_precision + policy_precision
    future_mean = (
        beliefs_mean * beliefs_precision + policy_mean * policy_precision
    ) / future_precision
    return future_mean, future_precision


def _compute_belief_preference_kl(
    beliefs_mean: ArrayLike,
    beliefs_precision: ArrayLike,
    preference_mean: ArrayLike,
    preference_precision: ArrayLike,
) -> jnp.ndarray:
    """Compute KL(beliefs || preferences) summed across preference dimensions."""
    gap_per_dim = kl_divergence(
        beliefs_mean,
        beliefs_precision,
        preference_mean,
        preference_precision,
    )
    return jnp.sum(gap_per_dim, axis=-1)


def _compute_policy_preference_kl(
    policy_mean: jnp.ndarray,
    policy_precision: jnp.ndarray,
    preference_mean: jnp.ndarray,
    preference_precision: jnp.ndarray,
) -> jnp.ndarray:
    """Compute KL(policy || preference) summed across dimensions."""
    gap_per_dim = kl_divergence(
        policy_mean[None, :, :],
        policy_precision[None, :, :],
        preference_mean[:, None, :],
        preference_precision[:, None, :],
    )
    return jnp.sum(gap_per_dim, axis=-1)


def _compute_policy_preference_cross_entropy(
    policy_mean: jnp.ndarray,
    policy_precision: jnp.ndarray,
    preference_mean: jnp.ndarray,
    preference_precision: jnp.ndarray,
) -> jnp.ndarray:
    """Compute H(policy, preference) summed across preference dimensions.

    The cross-entropy counterpart of :func:`_compute_policy_preference_kl` (which uses
    KL). Equals KL plus the policy's entropy, so it also penalises diffuse
    (low-precision) policies.
    """
    cross_entropy_per_dimension = cross_entropy(
        policy_mean[None, :, :],
        policy_precision[None, :, :],
        preference_mean[:, None, :],
        preference_precision[:, None, :],
    )
    return jnp.sum(cross_entropy_per_dimension, axis=-1)


def _compute_expected_future_belief_kl(
    beliefs_mean: jnp.ndarray,
    beliefs_precision: jnp.ndarray,
    preference_mean: jnp.ndarray,
    preference_precision: jnp.ndarray,
    policy_mean: jnp.ndarray,
    policy_precision: jnp.ndarray,
) -> jnp.ndarray:
    """Compute KL(Future_Belief || Preferences) using precision-weighted combination."""
    future_mean, future_precision = _compute_expected_future_belief(
        beliefs_mean,
        beliefs_precision,
        policy_mean,
        policy_precision,
    )

    kl_per_dimension = kl_divergence(
        future_mean,
        future_precision,
        preference_mean[:, None, :],
        preference_precision[:, None, :],
    )
    return jnp.sum(kl_per_dimension, axis=-1)


def _compute_expected_free_energy(
    beliefs_mean: jnp.ndarray,
    beliefs_precision: jnp.ndarray,
    preference_mean: jnp.ndarray,
    preference_precision: jnp.ndarray,
    policy_mean: jnp.ndarray,
    policy_precision: jnp.ndarray,
) -> jnp.ndarray:
    r"""Compute Expected Free Energy of the post-election belief, per policy.

    For every policy the current belief is combined with that policy
    (:func:`_compute_expected_future_belief`) to obtain the *expected future belief*
    :math:`q^c_\text{future}`. The Expected Free Energy of voting for that
    candidate is the cross-entropy of this future world relative to the
    preference, which decomposes into a *risk* and an *ambiguity* term:

    .. math::

        G(c) = H\!\left(q^c_\text{future},\, P\right)
             = D_{KL}\!\left(q^c_\text{future} \,\|\, P\right)
             + H\!\left(q^c_\text{future}\right),

    i.e. a *risk* term (the KL of the future world to the preference) plus an
    *ambiguity* term (the entropy of the future world).

    Lower ``G`` is better. Minimising ``G`` is equivalent to maximising the
    expected log-preference of the world the vote produces
    (Bayesian decision theory), and to minimising Expected Free Energy
    (active inference).

    Parameters
    ----------
    beliefs_mean, beliefs_precision, preference_mean, preference_precision,
    policy_mean, policy_precision
        Per-agent ``(n_agents, n_dims)`` belief/preference arrays and
        ``(n_policies, n_dims)`` policy arrays.

    Returns
    -------
    ArrayLike, shape ``(n_agents, n_policies)``
        Expected Free Energy ``G(c)`` summed across preference dimensions.

    """
    future_mean, future_precision = _compute_expected_future_belief(
        beliefs_mean, beliefs_precision, policy_mean, policy_precision
    )
    preference_mean = preference_mean[:, None, :]
    preference_precision = preference_precision[:, None, :]

    cross_entropy_per_dimension = cross_entropy(
        future_mean,
        future_precision,
        preference_mean,
        preference_precision,
    )
    # risk + ambiguity = cross-entropy of the expected future world vs. preference
    return jnp.sum(cross_entropy_per_dimension, axis=-1)


def _compute_candidate_utilities(
    data: ElectionData,
    scoring_fn: ScoringFn = score_normalized,
) -> tuple[ArrayLike, ArrayLike, ArrayLike]:
    """Compute candidate utilities from belief and policy distances to preferences.

    Parameters
    ----------
    data : ElectionData
        Belief and preference arrays have shape (n_voters, n_preferences).
        Candidate policy arrays have shape (n_candidates, n_preferences).
        Each distribution contains ``mean`` and ``precision`` arrays.
    scoring_fn : ScoringFn
        Convert belief–preference KL and policy–preference KL into
        a utility for every voter–candidate pair.

    Returns
    -------
    candidate_utilities : ArrayLike, shape (n_voters, n_candidates)
        Utility of each candidate for each voter. Higher values indicate
        more desirable candidates.
    policy_preference_kl : ArrayLike, shape (n_voters, n_candidates)
        KL(policy || preference), summed across preference dimensions.
    belief_preference_kl : ArrayLike, shape (n_voters,)
        KL(belief || preference), summed across preference dimensions.
    """
    belief_preference_kl = _compute_belief_preference_kl(
        data["beliefs"]["mean"],
        data["beliefs"]["precision"],
        data["preferences"]["mean"],
        data["preferences"]["precision"],
    )
    policy_preference_kl = _compute_policy_preference_kl(
        data["candidates"]["mean"],
        data["candidates"]["precision"],
        data["preferences"]["mean"],
        data["preferences"]["precision"],
    )

    candidate_utilities = scoring_fn(
        belief_preference_kl,
        policy_preference_kl,
    )

    return (
        candidate_utilities,
        policy_preference_kl,
        belief_preference_kl,
    )
