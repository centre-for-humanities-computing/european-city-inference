"""Eligibility must survive response sampling, aggregation and compilation."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eci.decision import response_function_random
from eci.metrics import batch_compute_metrics
from eci.voting import vote_borda, vote_plurality, vote_quadratic


@pytest.fixture
def data():
    """Four voters choosing among four candidates."""
    return {
        "beliefs": {"mean": jnp.zeros((4, 1)), "precision": jnp.ones((4, 1))},
        "preferences": {"mean": jnp.zeros((4, 1)), "precision": jnp.ones((4, 1))},
        "candidates": {"mean": jnp.zeros((4, 1)), "precision": jnp.ones((4, 1))},
    }


@pytest.mark.parametrize(
    "rule",
    [
        vote_plurality,
        vote_borda,
        partial(vote_quadratic, num_votes=None),
        partial(vote_quadratic, num_votes=1),
        partial(vote_quadratic, num_votes=5),
    ],
)
@pytest.mark.parametrize("bind_mask", [False, True])
def test_masked_candidates_receive_no_votes_or_credits(data, rule, bind_mask):
    """Explicit and pre-bound masks work through jit/vmap and downstream metrics."""
    mask = jnp.array([False, True, False, True])
    response = (
        partial(response_function_random, mask=mask)
        if bind_mask
        else response_function_random
    )
    kwargs = {} if bind_mask else {"mask": mask}
    results = jax.jit(jax.vmap(lambda key: rule(data, response, key, **kwargs)))(
        jax.random.split(jax.random.key(0), 5)
    )
    assert jnp.all(results["votes_matrix"][:, :, ~mask] == 0)
    assert jnp.all(results["votes_matrix"] >= 0)
    assert jnp.all(results["softmax"][:, :, ~mask] == 0)
    assert jnp.all(mask[results["winner_index"]])
    assert jnp.array_equal(results["winner"], results["winner_index"])
    if "credits_spent" in results:
        assert jnp.all(results["credits_spent"][:, :, ~mask] == 0)
        np.testing.assert_allclose(
            results["credits_spent"].sum(axis=-1), 99.0, rtol=1e-6
        )
    assert (
        np.isfinite(
            batch_compute_metrics(results)[["winner_satisfaction", "vote_efficiency"]]
        )
        .all()
        .all()
    )


@pytest.mark.parametrize(
    "rule",
    [
        vote_borda,
        partial(vote_quadratic, budget=0.0),
    ],
)
def test_zero_point_ties_choose_an_eligible_candidate(data, rule):
    """One eligible Borda candidate or zero QV budget cannot elect an excluded one."""
    result = rule(
        data,
        response_function_random,
        jax.random.key(0),
        mask=jnp.array([False, False, True, False]),
    )
    assert jnp.all(result["votes_matrix"] == 0)
    assert int(result["winner_index"]) == 2
