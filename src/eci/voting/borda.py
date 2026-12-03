from typing import Any

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from eci.decision import ResponseFunction
from eci.decision.types import ElectionData
from eci.voting.types import VoteResult
from eci.voting.utils import _eligible_winner


def vote_borda(
    data: ElectionData,
    response_function: ResponseFunction,
    key: jax.Array,
    *args: Any,
    mask: ArrayLike | None = None,
    **kwargs: Any,
) -> VoteResult:
    """Perform Borda count voting.

    Each voter ranks the candidates by utility; a candidate scores
    ``n_candidates - 1`` points from a voter who ranks it first, down to ``0``
    for the least preferred. Candidates tied in a voter's ranking share the
    average points for their positions. Points are summed across voters and
    the highest total wins (ties broken by the lowest candidate index).

    Unlike plurality (one vote each), Borda uses each voter's full ordering, so
    it rewards broadly-acceptable candidates over narrowly-favoured ones.

    Parameters
    ----------
    data:
        Agent data (beliefs, preferences, candidates).
    response_function:
        Implements the :class:`~eci.decision.ResponseFunction` protocol. Only
        its returned ``candidate_utilities`` are used (to rank candidates).
    key:
        A JAX PRNG key used for seeding random operations.
    mask:
        Optional eligibility mask. Rankings include only eligible candidates;
        excluded candidates receive zero points. At least one must remain.

    Returns
    -------
    VoteResult
        See :class:`~eci.voting.types.VoteResult`. ``votes_matrix`` holds the
        per-(agent, candidate) Borda points.
    """
    if mask is not None:
        kwargs["mask"] = mask
    _, vote_probabilities, candidate_utilities, _ = response_function(
        data, key, *args, **kwargs
    )

    # Borda points per (agent, candidate) = number of candidates it strictly
    # outranks plus half a point per tied peer. This is the average rank and
    # avoids introducing candidate-index bias when utilities are equal.
    eligible = jnp.isfinite(candidate_utilities)
    eligible_pairs = eligible[:, :, None] & eligible[:, None, :]
    left = candidate_utilities[:, :, None]
    right = candidate_utilities[:, None, :]
    outranked_candidate_count = jnp.sum(
        (left > right) & eligible_pairs,
        axis=-1,
    )
    tied_peer_count = jnp.sum((left == right) & eligible_pairs, axis=-1) - 1
    votes_matrix = jnp.where(
        eligible, outranked_candidate_count + 0.5 * tied_peer_count, 0.0
    )
    votes_per_candidate = jnp.sum(votes_matrix, axis=0)
    winner = _eligible_winner(votes_per_candidate, candidate_utilities)

    return {
        "votes_matrix": votes_matrix,
        "votes_per_candidate": votes_per_candidate,
        "winner_index": winner,
        "winner": winner,
        "vote_probabilities": vote_probabilities,
        "softmax": vote_probabilities,
        "candidate_utilities": candidate_utilities,
        "votes": votes_per_candidate,
    }
