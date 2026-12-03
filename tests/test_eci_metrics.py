"""Tests for the two aggregate voting metrics and their batch interface."""

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from eci.decision import response_function_efe
from eci.metrics import batch_compute_metrics, compute_metrics
from eci.voting import vote_borda, vote_plurality, vote_quadratic


@pytest.mark.parametrize(
    ("utilities", "votes", "winner", "satisfaction", "efficiency"),
    [
        ([10.0, 5.0], [1, 0], 0, 10.0, 10.0),
        ([10.0, 5.0], [5, 5], 1, 5.0, 7.5),
        ([10.0, 5.0], [0, 0], 0, 10.0, 0.0),
        ([-2.0, -10.0], [1, 1], 0, -2.0, -6.0),
        ([4.0, -jnp.inf], [1, 0], 0, 4.0, 4.0),
        ([-jnp.inf, -jnp.inf], [0, 0], 0, -jnp.inf, 0.0),
        ([4.0, -jnp.inf], [0, 1], 1, -jnp.inf, -jnp.inf),
    ],
)
def test_metrics_preserve_utility_meaning_and_handle_abstention(
    utilities, votes, winner, satisfaction, efficiency
):
    """Negative utilities and masks keep their meaning without zero-vote NaNs."""
    metrics = compute_metrics(jnp.array([utilities]), jnp.array([votes]), winner)
    assert metrics["winner_satisfaction"] == satisfaction
    assert metrics["vote_efficiency"] == efficiency


def test_metrics_sum_over_voters():
    """Both metrics sum across voters rather than averaging the population."""
    utilities = jnp.array([[10.0, 0.0], [10.0, 5.0], [10.0, 0.0]])
    votes = jnp.array([[1, 0], [0, 1], [0, 0]])
    metrics = compute_metrics(utilities, votes, winner=0)
    assert metrics["winner_satisfaction"] == 30.0
    assert metrics["vote_efficiency"] == 15.0


def test_metrics_support_jit_with_masked_candidates():
    """Compiled metrics support a traced winner and masked, unvoted utilities."""
    metrics = jax.jit(compute_metrics)(
        jnp.array([[4.0, -jnp.inf]]), jnp.array([[1, 0]]), jnp.array(0)
    )
    assert metrics["winner_satisfaction"] == 4.0
    assert metrics["vote_efficiency"] == 4.0


def test_batch_metrics_preserve_simulation_identifiers_and_order():
    """Only current result fields are required, with identifiers kept in order."""
    simulation_results = {
        7: {
            "winner": 0,
            "votes_matrix": jnp.array([[1, 0], [1, 0]]),
            "candidate_utilities": jnp.array([[1.0, 0.0], [1.0, 0.0]]),
        },
        3: {
            "winner": 1,
            "votes_matrix": jnp.array([[0, 1], [0, 1]]),
            "candidate_utilities": jnp.array([[0.0, 2.0], [0.0, 1.0]]),
        },
    }
    metrics = batch_compute_metrics(simulation_results)
    assert isinstance(metrics, pd.DataFrame)
    assert metrics["simulation_id"].tolist() == [7, 3]
    assert metrics["winner_satisfaction"].tolist() == [2.0, 3.0]
    assert metrics["vote_efficiency"].tolist() == [2.0, 3.0]


def test_empty_batch_has_the_standard_columns():
    """No simulations produces an empty table with a usable schema."""
    metrics = batch_compute_metrics({})
    assert metrics.empty
    assert metrics.columns.tolist() == [
        "winner_satisfaction",
        "vote_efficiency",
        "simulation_id",
    ]


def test_batch_metrics_use_utilities_even_when_legacy_gaps_are_present():
    """An extra legacy distance must not silently replace utility scores."""
    metrics = batch_compute_metrics(
        {
            0: {
                "winner": 0,
                "votes_matrix": jnp.array([[1, 0]]),
                "candidate_utilities": jnp.array([[-2.0, -5.0]]),
                "pref_candidate_gap": jnp.array([[50.0, 0.0]]),
            }
        }
    )
    assert metrics.iloc[0]["winner_satisfaction"] == -2.0
    assert metrics.iloc[0]["vote_efficiency"] == -2.0


@pytest.mark.parametrize(
    "voting_function", [vote_plurality, vote_quadratic, vote_borda]
)
def test_batch_metrics_accept_current_voting_results(voting_function):
    """All three voting rules feed the same metrics interface using EFE utilities."""
    data = {
        "beliefs": {"mean": jnp.array([[0.2], [0.7]]), "precision": jnp.ones((2, 1))},
        "preferences": {
            "mean": jnp.array([[0.0], [1.0]]),
            "precision": jnp.ones((2, 1)),
        },
        "candidates": {
            "mean": jnp.array([[0.0], [1.0]]),
            "precision": jnp.ones((2, 1)),
        },
    }
    results = {
        index: voting_function(data, response_function_efe, key)
        for index, key in enumerate(jax.random.split(jax.random.key(42), 2))
    }
    metrics = batch_compute_metrics(results)
    assert metrics["simulation_id"].tolist() == [0, 1]
    assert np.isfinite(metrics[["winner_satisfaction", "vote_efficiency"]]).all().all()
