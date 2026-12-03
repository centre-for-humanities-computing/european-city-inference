"""Shared contracts for voting rules and their results."""

from typing import Any, NotRequired, Protocol, TypedDict

import jax
from jax.typing import ArrayLike

from eci.decision.response import ResponseFunction
from eci.decision.types import ElectionData


class VoteResult(TypedDict):
    """Result of an election, with JAX arrays throughout.

    ``votes_matrix`` has shape ``(voters, candidates)``: one-hot votes for
    plurality, integer votes for quadratic voting, and points for Borda.
    ``votes_per_candidate`` sums this matrix over voters. ``winner_index``
    is a scalar candidate array index; ties use the lowest eligible index.
    ``vote_probabilities`` and ``candidate_utilities`` have shape
    ``(voters, candidates)`` and describe the response function's distribution
    and masked scores. They do not represent the aggregated election outcome.

    Quadratic voting also returns ``credits_allocated``: credits assigned to
    each voter-candidate pair, before converting credits to integer votes.
    These allocations can differ from actual vote costs after rounding.
    Majority judgment also returns ``majority_grades``: each candidate's
    median grade.

    Batched simulations prepend a simulation axis to every array. Legacy keys
    remain available in 0.1; see the migration guide for their replacements.
    """

    votes_matrix: jax.Array
    votes_per_candidate: jax.Array
    winner_index: jax.Array
    vote_probabilities: jax.Array
    candidate_utilities: jax.Array
    credits_allocated: NotRequired[jax.Array]
    majority_grades: NotRequired[jax.Array]

    # Compatibility keys; not required from custom voting rules.
    softmax: NotRequired[jax.Array]
    credits_spent: NotRequired[jax.Array]
    votes: NotRequired[jax.Array]
    qv_votes_matrix: NotRequired[jax.Array]
    winner: NotRequired[jax.Array]


class VotingFunction(Protocol):
    """Callable accepted by ``Environment.simulate`` and ``simulate_batch``.

    Bind rule-specific options with ``functools.partial`` or pass them through
    the environment. A batched rule must be compatible with ``jax.vmap``.
    """

    def __call__(
        self,
        data: ElectionData,
        response_function: ResponseFunction,
        key: jax.Array,
        *args: Any,
        mask: ArrayLike | None = None,
        **kwargs: Any,
    ) -> VoteResult:
        """Aggregate an election using a response function and an explicit key."""
        ...
