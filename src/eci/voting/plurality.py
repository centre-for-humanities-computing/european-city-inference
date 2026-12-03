from typing import Any

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from eci.decision import ResponseFunction
from eci.decision.types import ElectionData
from eci.voting.types import VoteResult
from eci.voting.utils import _eligible_winner


def vote_plurality(
    data: ElectionData,
    response_function: ResponseFunction,
    key: jax.Array,
    *args: Any,
    mask: ArrayLike | None = None,
    **kwargs: Any,
) -> VoteResult:
    """Perform plurality voting.

    Each voter casts one vote (sampled by ``response_function``); the
    candidate with the most votes wins.

    Parameters
    ----------
    data:
        Agent data (beliefs, preferences, candidates).
    response_function:
        mechanism for how the agents votes.
    key:
        A JAX PRNG key used for seeding random operations.
    mask:
        Optional candidate eligibility mask. At least one candidate must remain.

    Returns
    -------
    VoteResult
        See :class:`~eci.voting.types.VoteResult` for the full
        field contract.
    """
    if mask is not None:
        kwargs["mask"] = mask
    selected_candidates, vote_probabilities, candidate_utilities, _ = response_function(
        data, key, *args, **kwargs
    )
    candidate_count = candidate_utilities.shape[1]

    votes_matrix = jax.nn.one_hot(
        selected_candidates,
        candidate_count,
        dtype=jnp.int32,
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
        "votes": selected_candidates,
    }
