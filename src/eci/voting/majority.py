from typing import Any

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from eci.decision import ResponseFunction
from eci.decision.types import ElectionData
from eci.voting.types import VoteResult


def vote_majority_judgment(
    data: ElectionData,
    response_function: ResponseFunction,
    key: jax.Array,
    *args: Any,
    number_of_grades: int = 6,
    mask: ArrayLike | None = None,
    **kwargs: Any,
) -> VoteResult:
    """Perform majority judgment voting (Balinski & Laraki).

    Each voter grades every candidate on a common scale ``0`` (worst) to
    ``number_of_grades - 1`` (best). A candidate's *majority grade* is its
    median grade (lower median for an even number of voters), and the highest
    majority grade wins. Ties are broken with the majority gauge: with ``p``
    the share of grades above the median and ``q`` the share below, a candidate
    scores ``median + p`` if ``p > q`` and ``median - q`` otherwise. Remaining
    ties go to the lowest candidate index.

    Grades are relative to each voter: utilities are rescaled so the voter's
    best eligible candidate gets the top grade and the worst gets grade 0. A
    voter indifferent between all candidates gives everyone the middle grade.

    Parameters
    ----------
    data:
        Agent data (beliefs, preferences, candidates).
    response_function:
        Implements the :class:`~eci.decision.ResponseFunction` protocol. Only
        its returned ``candidate_utilities`` are used (to grade candidates).
    key:
        A JAX PRNG key used for seeding random operations.
    number_of_grades:
        Size of the grading scale (default 6, e.g. "reject" to "excellent").
    mask:
        Optional eligibility mask. Excluded candidates receive grade 0 and
        cannot win. At least one candidate must remain.

    Returns
    -------
    VoteResult
        See :class:`~eci.voting.types.VoteResult`. ``votes_matrix`` holds the
        per-(agent, candidate) grades and ``majority_grades`` each candidate's
        median grade.
    """
    if mask is not None:
        kwargs["mask"] = mask
    _, vote_probabilities, candidate_utilities, _ = response_function(
        data, key, *args, **kwargs
    )

    # ponytail: grades are relative to each voter's own range of utilities;
    # use absolute utility thresholds if grades must be comparable across voters.
    eligible = jnp.isfinite(candidate_utilities)
    lowest = jnp.min(jnp.where(eligible, candidate_utilities, jnp.inf), axis=1)
    highest = jnp.max(jnp.where(eligible, candidate_utilities, -jnp.inf), axis=1)
    spread = (highest - lowest)[:, None]
    relative = jnp.where(
        spread > 0,
        (candidate_utilities - lowest[:, None]) / jnp.where(spread > 0, spread, 1.0),
        0.5,
    )
    top_grade = number_of_grades - 1
    votes_matrix = jnp.where(
        eligible, jnp.round(relative * top_grade).astype(jnp.int32), 0
    )

    voter_count = votes_matrix.shape[0]
    majority_grades = jnp.sort(votes_matrix, axis=0)[(voter_count - 1) // 2]
    above = jnp.mean(votes_matrix > majority_grades, axis=0)
    below = jnp.mean(votes_matrix < majority_grades, axis=0)
    gauge = majority_grades + jnp.where(above > below, above, -below)
    winner = jnp.argmax(jnp.where(jnp.any(eligible, axis=0), gauge, -jnp.inf))
    votes_per_candidate = jnp.sum(votes_matrix, axis=0)

    return {
        "votes_matrix": votes_matrix,
        "votes_per_candidate": votes_per_candidate,
        "winner_index": winner,
        "winner": winner,
        "vote_probabilities": vote_probabilities,
        "softmax": vote_probabilities,
        "candidate_utilities": candidate_utilities,
        "votes": votes_per_candidate,
        "majority_grades": majority_grades,
    }
