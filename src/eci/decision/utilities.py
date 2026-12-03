import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from eci.decision.scoring import ScoringFn, score_normalized
from eci.decision.types import ElectionData
from eci.maths import cross_entropy, kl_divergence


def get_expected_future_belief_gap(
    beliefs_mean: jax.Array,
    beliefs_precision: jax.Array,
    cand_mean: jax.Array,
    cand_precision: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Fuse each agent's belief with each candidate using their precisions.

    Treat the belief as a Gaussian prior and the candidate platform as a
    Gaussian observation, independently for each dimension. The precisions
    add, and the resulting mean is their precision-weighted average.

    Parameters
    ----------
    beliefs_mean : jax.Array
        Belief means for each agent and dimension.
    beliefs_precision : jax.Array
        Belief precisions (inverse variances) for each agent and dimension.
        Values must be strictly positive.
    cand_mean : jax.Array
        Means for each candidate and dimension.
    cand_precision : jax.Array
        Precisions (inverse variances) for each candidate and dimension.
        Values must be strictly positive.

    Returns
    -------
    future_mean : jax.Array
        Fused means for each agent, candidate, and dimension.
    future_precision : jax.Array
        Fused precisions for each agent, candidate, and dimension.
    """
    b_mean = beliefs_mean[:, None, :]
    b_prec = beliefs_precision[:, None, :]
    c_mean = cand_mean[None, :, :]
    c_prec = cand_precision[None, :, :]

    future_prec = b_prec + c_prec
    future_mean = (b_mean * b_prec + c_mean * c_prec) / future_prec
    return future_mean, future_prec


def compute_belief_preference_divergence(
    beliefs_mean: ArrayLike,
    beliefs_precision: ArrayLike,
    pref_mean: ArrayLike,
    pref_precision: ArrayLike,
) -> jax.Array:
    """Compute KL(belief || preference) for each agent.

    Sum the per-dimension divergences, treating dimensions as independent.

    Parameters
    ----------
    beliefs_mean : ArrayLike
        Belief means for each agent and dimension.
    beliefs_precision : ArrayLike
        Belief precisions (inverse variances) for each agent and dimension.
        Values must be strictly positive.
    pref_mean : ArrayLike
        Preference means for each agent and dimension.
    pref_precision : ArrayLike
        Preference precisions (inverse variances) for each agent and dimension.
        Values must be strictly positive.

    Returns
    -------
    belief_preference_gap : jax.Array
        KL(belief || preference) for each agent, summed across dimensions.
    """
    gap_per_dim = kl_divergence(
        beliefs_mean,
        beliefs_precision,
        pref_mean,
        pref_precision,
    )
    return jnp.sum(gap_per_dim, axis=-1)


def compute_candidate_preference_divergence(
    cand_mean: jax.Array,
    cand_precision: jax.Array,
    pref_mean: jax.Array,
    pref_precision: jax.Array,
) -> jax.Array:
    """Compute KL(candidate || preference) for each agent and candidate.

    Sum the per-dimension divergences, treating dimensions as independent.
    The candidate is the first distribution in the KL divergence; the agent's
    preference is the second.

    Parameters
    ----------
    cand_mean : jax.Array
        Means for each candidate and dimension.
    cand_precision : jax.Array
        Precisions (inverse variances) for each candidate and dimension.
        Values must be strictly positive.
    pref_mean : jax.Array
        Preference means for each agent and dimension.
    pref_precision : jax.Array
        Preference precisions (inverse variances) for each agent and dimension.
        Values must be strictly positive.

    Returns
    -------
    preference_candidate_gap : jax.Array
        KL(candidate || preference) for each agent and candidate,
        summed across dimensions.
    """
    gap_per_dim = kl_divergence(
        cand_mean[None, :, :],
        cand_precision[None, :, :],
        pref_mean[:, None, :],
        pref_precision[:, None, :],
    )
    return jnp.sum(gap_per_dim, axis=-1)


def compute_candidate_preference_cross_entropy(
    cand_mean: jax.Array,
    cand_precision: jax.Array,
    pref_mean: jax.Array,
    pref_precision: jax.Array,
) -> jax.Array:
    """Compute H(candidate, preference) for each agent and candidate.

    Sum the per-dimension cross-entropies, treating dimensions as independent.
    This equals KL(candidate || preference) plus the candidate's entropy.
    Lower values indicate a better match under this score.

    Parameters
    ----------
    cand_mean : jax.Array
        Means for each candidate and dimension.
    cand_precision : jax.Array
        Precisions (inverse variances) for each candidate and dimension.
        Values must be strictly positive.
    pref_mean : jax.Array
        Preference means for each agent and dimension.
    pref_precision : jax.Array
        Preference precisions (inverse variances) for each agent and dimension.
        Values must be strictly positive.

    Returns
    -------
    cross_entropy_gap : jax.Array
        H(candidate, preference) for each agent and candidate,
        summed across dimensions.
    """
    cross_entropy_per_dimension = cross_entropy(
        cand_mean[None, :, :],
        cand_precision[None, :, :],
        pref_mean[:, None, :],
        pref_precision[:, None, :],
    )
    return jnp.sum(cross_entropy_per_dimension, axis=-1)


def compute_expected_free_energy(
    beliefs_mean: jax.Array,
    beliefs_precision: jax.Array,
    pref_mean: jax.Array,
    pref_precision: jax.Array,
    cand_mean: jax.Array,
    cand_precision: jax.Array,
) -> jax.Array:
    """Compute the model's expected free energy for each agent and candidate.

    Fuse the belief with each candidate using :func:`_fuse_belief_candidate`.
    The score used here is the cross-entropy H(future belief, preference),
    summed across independent dimensions. It equals
    KL(future belief || preference) plus the future belief's entropy.
    Lower values indicate a better match under this score.

    Parameters
    ----------
    beliefs_mean : jax.Array
        Belief means for each agent and dimension.
    beliefs_precision : jax.Array
        Belief precisions (inverse variances) for each agent and dimension.
        Values must be strictly positive.
    pref_mean : jax.Array
        Preference means for each agent and dimension.
    pref_precision : jax.Array
        Preference precisions (inverse variances) for each agent and dimension.
        Values must be strictly positive.
    cand_mean : jax.Array
        Means for each candidate and dimension.
    cand_precision : jax.Array
        Precisions (inverse variances) for each candidate and dimension.
        Values must be strictly positive.

    Returns
    -------
    free_energy : jax.Array
        H(future belief, preference) for each agent and candidate,
        summed across dimensions.
    """
    future_mean, future_prec = get_expected_future_belief_gap(
        beliefs_mean, beliefs_precision, cand_mean, cand_precision
    )
    p_mean = pref_mean[:, None, :]
    p_prec = pref_precision[:, None, :]

    # risk + ambiguity = cross-entropy of the expected future world vs. preference
    return jnp.sum(cross_entropy(future_mean, future_prec, p_mean, p_prec), axis=-1)


def compute_candidate_utilities(
    data: ElectionData,
    scoring_fn: ScoringFn = score_normalized,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate a utility score for each agent and candidate.

    Parameters
    ----------
    data : ElectionData
        Election data containing beliefs, preferences, and candidates,
        each with mean and precision arrays.
        Precisions are inverse variances and must be strictly positive.
    scoring_fn : ScoringFn, optional
        Function converting the belief-preference and candidate-preference
        KL divergences into a utility score for each agent and candidate.
        Defaults to score_normalized. Higher utilities favour a candidate.

    Returns
    -------
    preference_score_per_agent : jax.Array
        Scores for each agent and candidate, before masking and softmax.
        Custom scoring outputs are converted to JAX arrays.
    preference_candidate_gap : jax.Array
        KL(candidate || preference) for each agent and candidate,
        summed across dimensions.
    belief_preference_gap : jax.Array
        KL(belief || preference) for each agent, summed across dimensions.
    """
    belief_preference_gap = compute_belief_preference_divergence(
        data["beliefs"]["mean"],
        data["beliefs"]["precision"],
        data["preferences"]["mean"],
        data["preferences"]["precision"],
    )
    preference_candidate_gap = compute_candidate_preference_divergence(
        data["candidates"]["mean"],
        data["candidates"]["precision"],
        data["preferences"]["mean"],
        data["preferences"]["precision"],
    )

    preference_score_per_agent = scoring_fn(
        belief_preference_gap,
        preference_candidate_gap,
    )
    return (
        jnp.asarray(preference_score_per_agent),
        preference_candidate_gap,
        belief_preference_gap,
    )
