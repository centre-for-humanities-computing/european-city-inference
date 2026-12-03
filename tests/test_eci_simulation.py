from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from eci.data import get_voter_trajectory_data
from eci.decision import compute_candidate_utilities
from eci.environment import EnvConfig, make_environment
from eci.simulation import infer, simulate, simulate_many, vote_with
from eci.voting import vote_plurality


def kl_utility(data):
    """Return KL-based candidate utilities."""
    return compute_candidate_utilities(data)[0]


ENV = make_environment(EnvConfig(6, 3, 2, number_of_steps=20, observation_seed=1))
VOTE = vote_with(vote_plurality)


def test_infer_matches_batch_hgf_and_utilities():
    """Inference matches the batch HGF run and its utilities."""
    out = infer(ENV, kl_utility)
    reference = ENV.perceptual.run(ENV.population, ENV.observations)
    node = reference["preferences_idx"][0]
    np.testing.assert_allclose(
        out["beliefs"]["mean"][:, :, 0],
        reference["node_trajectories"][node]["expected_mean"].T,
        atol=1e-5,
    )
    assert out["utilities"].shape == (20, 6, 3)
    traj = get_voter_trajectory_data(ENV, out["beliefs"], voter_id=2, pref_idx=1)
    assert traj["expected_mean"].shape == (20,)


def test_simulate_under_jit_and_many():
    """Simulation runs under jit and over a batch of keys."""
    run = jax.jit(lambda key, env: simulate(key, env, kl_utility, VOTE))
    out = run(jax.random.key(0), ENV)
    assert out["vote"]["votes_matrix"].shape == (6, 3)
    many = simulate_many(jax.random.split(jax.random.key(0), 4), ENV, kl_utility, VOTE)
    assert many["vote"]["winner_index"].shape == (4,)
    assert many["metrics"]["winner_satisfaction"].shape == (4,)


def test_shared_and_individual_observations_agree():
    """Shared observations equal the same observations given per agent."""
    individual = replace(
        ENV, observations=jnp.broadcast_to(ENV.observations, (6, 20, 2))
    )
    np.testing.assert_allclose(
        infer(ENV, kl_utility)["utilities"],
        infer(individual, kl_utility)["utilities"],
        atol=1e-5,
    )
