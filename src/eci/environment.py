from dataclasses import dataclass
from secrets import randbits

import jax

from eci.observations import generate_observations
from eci.perceptual import PerceptualModel
from eci.population import Population, PopulationConfig


@dataclass
class EnvConfig:
    """Settings used by :func:`make_environment`.

    Attributes
    ----------
    number_of_voters, number_of_candidates, number_of_preferences : int
        Population dimensions.
    number_of_steps : int
        Observations per voter. Default 362.
    seed : int
        Seed for the population. Does not control observations.
    shock : bool
        Apply a permanent abrupt change at ``number_of_steps // 3``.
    observation_seed : int or None
        Seed for the observations. None gives a fresh stream.
    observation_range : tuple of float
        Lower and upper observation bounds.
    precision_state : float
        Initial precision of the HGF input nodes.
    tonic_volatility_mean, tonic_volatility_std : float
        Distribution of the voters' tonic volatility.
    """

    number_of_voters: int
    number_of_candidates: int
    number_of_preferences: int
    number_of_steps: int = 362
    seed: int = 42
    shock: bool = False
    observation_seed: int | None = None
    observation_range: tuple[float, float] = (0.0, 1.0)
    precision_state: float = 100.0
    tonic_volatility_mean: float = -2.0
    tonic_volatility_std: float = 0.01


@dataclass(frozen=True)
class Environment:
    """What a simulation runs on. Immutable; change it with ``dataclasses.replace``.

    Attributes
    ----------
    population : Population
        Voter preferences, tonic volatilities and candidate policies.
    observations : jax.Array
        Shared ``(steps, preferences)`` or individual
        ``(voters, steps, preferences)`` streams.
    perceptual : PerceptualModel
        HGF template (static under ``jit``).
    """

    population: Population
    observations: jax.Array
    perceptual: PerceptualModel


jax.tree_util.register_dataclass(
    Environment,
    data_fields=["population", "observations"],
    meta_fields=["perceptual"],
)


def make_environment(config: EnvConfig) -> Environment:
    """Sample a population and a shared observation stream from ``config``."""
    population = Population.random(PopulationConfig.from_env_config(config))
    seed = randbits(32) if config.observation_seed is None else config.observation_seed
    lower_bound, upper_bound = config.observation_range
    observations = generate_observations(
        key=jax.random.key(seed),
        n_steps=config.number_of_steps,
        nodes=config.number_of_preferences,
        shock=config.shock,
        shock_start=config.number_of_steps // 3,
        shock_end=config.number_of_steps,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
    )
    return Environment(
        population, observations, PerceptualModel.from_env_config(config)
    )
