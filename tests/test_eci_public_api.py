"""Public contracts and the compatibility bridge used by existing notebooks."""

from dataclasses import FrozenInstanceError, asdict, replace
from inspect import signature

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import eci.decision as decision
import eci.plots as plots
import eci.voting as voting
from eci.environment import EnvConfig
from eci.population import Population, PopulationConfig
from eci.voting.types import VoteResult


@pytest.mark.parametrize("config_class", [EnvConfig, PopulationConfig])
def test_config_names_support_dataclass_tools(config_class):
    """Explicit field names support signatures, serialization and replacement."""
    config = config_class(
        number_of_voters=2, number_of_candidates=3, number_of_preferences=1
    )
    assert config == config_class(2, 3, 1)
    assert "number_of_preferences" in signature(config_class).parameters
    assert asdict(config)["number_of_preferences"] == 1
    assert replace(config, number_of_preferences=4).number_of_preferences == 4


def test_config_field_assignment_preserves_mutability():
    """EnvConfig is mutable while PopulationConfig is frozen."""
    config = EnvConfig(2, 3, 1)
    config.number_of_preferences = 4
    assert config.number_of_preferences == 4
    with pytest.raises(FrozenInstanceError):
        PopulationConfig(2, 3, 1).number_of_preferences = 4


@pytest.mark.parametrize("module", [decision, voting, plots])
def test_public_exports_exclude_private_names(module):
    """Star imports and documented exports expose only supported public names."""
    assert all(not name.startswith("_") for name in module.__all__)
    assert all(hasattr(module, name) for name in module.__all__)


@pytest.mark.parametrize(
    "rule", [voting.vote_plurality, voting.vote_borda, voting.vote_quadratic]
)
def test_vote_contract_and_legacy_keys_under_jit(rule):
    """Every rule produces canonical array outputs and equal compatibility keys."""
    population = Population.random(PopulationConfig(2, 3, 1))
    preferences = {
        "mean": population.voter_means,
        "precision": population.voter_precisions,
    }
    data = {
        "preferences": preferences,
        "beliefs": preferences,
        "candidates": {
            "mean": population.candidate_means,
            "precision": population.candidate_precisions,
        },
    }
    result = jax.jit(lambda key: rule(data, decision.response_function_random, key))(
        jax.random.key(4)
    )
    assert VoteResult.__required_keys__ <= result.keys()
    assert all(isinstance(value, jax.Array) for value in result.values())
    np.testing.assert_array_equal(result["softmax"], result["vote_probabilities"])
    if rule is voting.vote_quadratic:
        np.testing.assert_array_equal(
            result["credits_allocated"], result["credits_spent"]
        )
        new = rule(
            data,
            decision.response_function_random,
            jax.random.key(0),
            maximum_number_of_candidates=1,
        )
        assert jnp.all(jnp.sum(new["credits_allocated"] > 0, axis=1) <= 1)
