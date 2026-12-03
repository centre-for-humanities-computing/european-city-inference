"""Tests for majority judgment voting."""

import jax
import jax.numpy as jnp

from eci.simulation import vote_with
from eci.voting import vote_majority_judgment

VOTE = vote_with(vote_majority_judgment, number_of_grades=5)
KEY = jax.random.key(0)


def test_grades_medians_and_winner():
    """Grades span each voter's range; the highest median grade wins."""
    utilities = jnp.array(
        [
            [0.0, 1.0, 0.5],  # grades [0, 4, 2]
            [0.0, 0.5, 1.0],  # grades [0, 2, 4]
            [1.0, 0.75, 0.0],  # grades [4, 3, 0]
        ]
    )
    result = VOTE(utilities, KEY)
    assert result["votes_matrix"].tolist() == [[0, 4, 2], [0, 2, 4], [4, 3, 0]]
    assert result["majority_grades"].tolist() == [0, 3, 2]
    assert int(result["winner_index"]) == 1


def test_median_winner_differs_from_highest_total():
    """A polarising candidate with the highest total loses to a consensual one."""
    utilities = jnp.array(
        [
            [1.0, 0.5, 0.0],
            [1.0, 0.5, 0.0],
            [0.0, 1.0, 0.25],
            [0.0, 1.0, 0.25],
            [0.0, 1.0, 0.25],
        ]
    )
    result = VOTE(utilities, KEY)
    assert result["majority_grades"].tolist() == [0, 4, 1]
    assert int(result["winner_index"]) == 1


def test_gauge_breaks_ties_and_mask_excludes():
    """Equal medians are split by the majority gauge; masked candidates lose."""
    utilities = jnp.array(
        [
            [0.5, 1.0, 0.0],  # grades [2, 4, 0]
            [0.5, 1.0, 0.0],
            [0.0, 0.5, 1.0],  # grades [0, 2, 4]
            [0.0, 0.5, 1.0],
            [1.0, 0.5, 0.0],  # grades [4, 2, 0]
        ]
    )
    result = VOTE(utilities, KEY)
    assert result["majority_grades"].tolist() == [2, 2, 0]
    assert int(result["winner_index"]) == 1  # more grades above its median
    masked = vote_with(vote_majority_judgment, mask=jnp.array([True, False, True]))(
        utilities, KEY
    )
    assert int(masked["votes_matrix"][:, 1].sum()) == 0
    assert int(masked["winner_index"]) != 1
    indifferent = jax.jit(VOTE)(jnp.zeros((3, 3)), KEY)
    assert indifferent["votes_matrix"].tolist() == [[2] * 3] * 3
