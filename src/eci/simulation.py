"""Functional simulation core.

One agent step is ``observe`` (HGF belief update) then ``utility``; after the
last step, the population votes and the vote is scored. Many simulations are a
``vmap`` over keys.

    infer:    observe -> utility -> ... -> observe -> utility
    simulate: infer -> vote -> metrics
"""

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp

from eci.decision.response import ResponseFunction
from eci.decision.sampling import sample_from_utilities
from eci.decision.types import ElectionData, GaussianParameters
from eci.environment import Environment
from eci.metrics import compute_metrics
from eci.perceptual import BeliefState, PerceptualModel
from eci.population import Population
from eci.voting.types import VoteResult, VotingFunction

UtilityFn = Callable[[ElectionData], jax.Array]
"""Election data -> utilities with shape ``(voters, candidates)``."""
VoteFn = Callable[[jax.Array, jax.Array], VoteResult]
"""``(utilities, key)`` -> vote result."""


def observe(perceptual: PerceptualModel, state: BeliefState, observation: jax.Array):
    """Update one agent's beliefs with one observation of shape ``(preferences,)``."""
    n = observation.shape[0]
    values = tuple(observation[i : i + 1] for i in range(n))
    observed = tuple(jnp.ones((), dtype=int) for _ in range(n))
    state, _ = perceptual.network.scan_fn(state, (values, observed, 1.0, None))
    return state


def read_beliefs(perceptual: PerceptualModel, state: BeliefState) -> GaussianParameters:
    """Read the expected belief over preference dimensions, keeping any leading axes."""
    idxs = perceptual.network.input_idxs
    return {
        "mean": jnp.stack([state[i]["expected_mean"] for i in idxs], axis=-1),
        "precision": jnp.stack([state[i]["expected_precision"] for i in idxs], axis=-1),
    }


def election_data(population: Population, beliefs: GaussianParameters) -> ElectionData:
    """Bundle beliefs with the population's preferences and candidate policies."""
    return {
        "beliefs": beliefs,
        "preferences": {
            "mean": population.voter_means,
            "precision": population.voter_precisions,
        },
        "candidates": {
            "mean": population.candidate_means,
            "precision": population.candidate_precisions,
        },
    }


# Adapters: reuse the ``eci.decision`` response functions and ``eci.voting``
# rules as the utility and vote steps of a simulation.
def utility_from(response_function: ResponseFunction, **kwargs) -> UtilityFn:
    """Keep only the utilities of an ``eci.decision`` response function."""
    return lambda data: response_function(data, jax.random.key(0), **kwargs)[2]


def vote_with(voting_function: VotingFunction, **kwargs) -> VoteFn:
    """Turn an ``eci.voting`` rule into a ``(utilities, key) -> VoteResult``."""

    def vote(utilities, key):
        def respond(_data, k, *_, mask=None, **__):
            return sample_from_utilities(utilities, k, mask)

        return voting_function(None, respond, key, **kwargs)

    return vote


def infer(env: Environment, utility_fn: UtilityFn) -> dict:
    """Observe then compute utilities at every step, for every voter.

    Returns ``beliefs`` (mean and precision, ``(steps, voters, preferences)``)
    and ``utilities`` (``(steps, voters, candidates)``).
    """
    population = env.population
    observations = jnp.asarray(env.observations)
    if observations.ndim == 2:
        observations = jnp.broadcast_to(
            observations, (population.number_of_voters, *observations.shape)
        )
    observe_all = jax.vmap(partial(observe, env.perceptual))

    def step(states, observation_t):
        states = observe_all(states, observation_t)
        beliefs = read_beliefs(env.perceptual, states)
        data = election_data(population, beliefs)
        return states, (beliefs, utility_fn(data))

    initial = env.perceptual.initialize_population(population)
    _, (beliefs, utilities) = jax.lax.scan(step, initial, observations.swapaxes(0, 1))
    return {"beliefs": beliefs, "utilities": utilities}


def simulate(key: jax.Array, env: Environment, utility_fn: UtilityFn, vote_fn: VoteFn):
    """``infer``, then vote on the last step's utilities and score the vote."""
    out = infer(env, utility_fn)
    vote = vote_fn(out["utilities"][-1], key)
    metrics = compute_metrics(
        vote["candidate_utilities"], vote["votes_matrix"], vote["winner_index"]
    )
    return {**out, "vote": vote, "metrics": metrics}


def simulate_many(keys: jax.Array, env: Environment, utility_fn, vote_fn) -> dict:
    """``simulate`` for each key; outputs gain a leading simulation axis.

    Belief updates do not depend on the key, so ``vmap`` computes them once.
    For several environments, ``vmap`` ``simulate`` over a batched ``env``.
    """
    return jax.vmap(lambda key: simulate(key, env, utility_fn, vote_fn))(keys)
