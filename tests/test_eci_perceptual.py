from copy import deepcopy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eci.environment import EnvConfig, make_environment


def assert_trees_close(actual, expected):
    """Compare complete belief states, allowing float32 batching differences."""
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for actual_values, expected_values in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected)
    ):
        np.testing.assert_allclose(actual_values, expected_values, rtol=1e-5, atol=1e-6)


@pytest.fixture
def environment():
    """Small population with distinct parameters and a changing world."""
    return make_environment(
        EnvConfig(
            number_of_voters=3,
            number_of_candidates=2,
            number_of_preferences=2,
            number_of_steps=6,
            shock=True,
            observation_seed=42,
            tonic_volatility_std=1.0,
        )
    )


def test_single_agent_updates_continue_without_mutating_inputs(environment):
    """Split inference matches a full stream, including all trajectories."""
    model = environment.perceptual
    population = environment.population
    observations = environment.observations
    template_before = deepcopy(model.network.attributes)

    with jax.checking_leaks():
        state = model.initialize_state(
            population.voter_means[0],
            population.voter_precisions[0],
            population.voter_volatilities[0],
        )
        state_before = deepcopy(state)
        full_state, full_trajectories = model.update(state, observations)
        first_state, first_trajectories = model.update(state, observations[:2])
        first_state_before = deepcopy(first_state)
        final_state, last_trajectories = jax.jit(model.update)(
            first_state, observations[2:]
        )

    combined = jax.tree.map(
        lambda first, last: jnp.concatenate((first, last), axis=0),
        first_trajectories,
        last_trajectories,
    )
    assert_trees_close((final_state, combined), (full_state, full_trajectories))
    assert_trees_close(state, state_before)
    assert_trees_close(first_state, first_state_before)
    assert_trees_close(model.network.attributes, template_before)
    assert model.network.last_attributes is None
    assert model.network.node_trajectories == {}


@pytest.mark.parametrize("shared_observations", [True, False])
def test_batch_updates_continue_and_match_individual_agents(
    environment, shared_observations
):
    """Vectorized continuation preserves each agent's state and observations."""
    model = environment.perceptual
    population = environment.population
    observations = environment.observations
    if not shared_observations:
        observations = jnp.stack([observations + offset for offset in (0.0, 0.2, -0.3)])

    with jax.checking_leaks():
        states = model.initialize_population(population)
        states_before = deepcopy(states)
        full_states, full_trajectories = model.update_batch(
            states, observations, shared_observations=shared_observations
        )
        chunks = (
            (observations[:2], observations[2:])
            if shared_observations
            else (observations[:, :2], observations[:, 2:])
        )
        first_states, first_trajectories = model.update_batch(
            states, chunks[0], shared_observations=shared_observations
        )
        first_states_before = deepcopy(first_states)
        final_states, last_trajectories = jax.jit(
            model.update_batch, static_argnames=("shared_observations",)
        )(first_states, chunks[1], shared_observations=shared_observations)

    combined = jax.tree.map(
        lambda first, last: jnp.concatenate((first, last), axis=1),
        first_trajectories,
        last_trajectories,
    )
    assert_trees_close((final_states, combined), (full_states, full_trajectories))
    assert_trees_close(states, states_before)
    assert_trees_close(first_states, first_states_before)
    assert model.network.last_attributes is None
    assert model.network.node_trajectories == {}

    for index in range(population.n_voters):
        state = model.initialize_state(
            population.voter_means[index],
            population.voter_precisions[index],
            population.voter_volatilities[index],
        )
        assert_trees_close(state, jax.tree.map(lambda x: x[index], states))
        individual = model.update(
            state, observations if shared_observations else observations[index]
        )
        batched = jax.tree.map(lambda x: x[index], (final_states, combined))
        assert_trees_close(individual, batched)


@pytest.mark.parametrize("shock", [False, True])
def test_population_inference_matches_individual_voters(shock):
    """Batching preserves individual results and leaves no tracers in the model."""
    environment = make_environment(
        EnvConfig(
            number_of_voters=3,
            number_of_candidates=2,
            number_of_preferences=2,
            number_of_steps=6,
            shock=shock,
            observation_seed=42,
            tonic_volatility_std=1.0,
        )
    )
    model = environment.perceptual
    initial_attributes = deepcopy(model.network.attributes)

    with jax.checking_leaks():
        first_result = model.run(environment.population, environment.observations)
        repeated_result = model.run(environment.population, environment.observations)

    np.testing.assert_equal(
        jax.device_get(first_result), jax.device_get(repeated_result)
    )
    np.testing.assert_equal(
        jax.device_get(model.network.attributes), jax.device_get(initial_attributes)
    )
    assert model.network.last_attributes is None
    assert model.network.node_trajectories == {}

    for voter_index in range(environment.population.number_of_voters):
        individual_result = model.run_single_voter(
            environment.population.voter_means[voter_index],
            environment.population.voter_precisions[voter_index],
            environment.population.voter_volatilities[voter_index],
            environment.observations,
        )
        batched_result = jax.tree.map(
            lambda values: values[voter_index],
            (first_result["last_attributes"], first_result["node_trajectories"]),
        )
        # Scalar and batched arithmetic can differ slightly in float32.
        assert jax.tree.structure(batched_result) == jax.tree.structure(
            individual_result
        )
        for batched_values, individual_values in zip(
            jax.tree.leaves(batched_result), jax.tree.leaves(individual_result)
        ):
            np.testing.assert_allclose(
                batched_values, individual_values, rtol=1e-5, atol=1e-6
            )
