from copy import deepcopy
from typing import TYPE_CHECKING, Any, TypeAlias

import jax.numpy as jnp
from jax import vmap
from jax.typing import ArrayLike
from pyhgf.model import Network

from eci.population import Population

if TYPE_CHECKING:
    from eci.environment import EnvConfig

BeliefState: TypeAlias = dict[int, dict[str, Any]]
BeliefTrajectories: TypeAlias = dict[int, dict[str, Any]]


class PerceptualModel:
    """Hierarchical Gaussian Filter model.

    Initialize an agent's state once, then pass the returned state into each
    successive update.

    Parameters
    ----------
    number_of_preferences : int
        Number of observation nodes, each with a value and volatility parent.
    initial_precision : float
        Initial precision and expected precision of the input nodes.
    volatility_update_type : str
        Volatility update rule.

    Attributes
    ----------
    network : Network
    """

    def __init__(
        self,
        number_of_preferences: int,
        *,
        initial_precision: float = 100.0,
        volatility_update_type: str = "unbounded",
    ):
        self.network = Network(volatility_updates=volatility_update_type)
        self.network.add_nodes(
            kind="continuous-state",
            n_nodes=number_of_preferences,
            precision=initial_precision,
            expected_precision=initial_precision,
        )
        for input_node_index in range(number_of_preferences):
            self.network.add_nodes(value_children=input_node_index)
            self.network.add_nodes(volatility_children=input_node_index)
        self.network.create_belief_propagation_fn()

    @classmethod
    def from_env_config(
        cls, environment_configuration: "EnvConfig"
    ) -> "PerceptualModel":
        """Build the model from the environment's dimensions and precision.

        Parameters
        ----------
        environment_configuration : EnvConfig
            Configuration supplying ``number_of_preferences`` and ``precision_state``.

        Returns
        -------
        PerceptualModel
            Model using the default volatility update rule.
        """
        return cls(
            number_of_preferences=environment_configuration.number_of_preferences,
            initial_precision=environment_configuration.precision_state,
        )

    def initialize_state(
        self,
        preference_means: ArrayLike,
        preference_precisions: ArrayLike,
        tonic_volatility: ArrayLike,
        *,
        network: Network | None = None,
    ) -> BeliefState:
        """Create one agent's initial state.

        Parameters
        ----------
        preference_means, preference_precisions : Array, shape (preferences,)
            Agent preferences stored in the global metadata for vote read-out.
        tonic_volatility : Array, scalar
            Tonic volatility of each input node's value parent.
        network : Network, optional
            Custom template to copy. Use the same topology in :meth:`update`.

        Returns
        -------
        state : dict
            HGF attributes as a JAX pytree, including individual parameters.
        """
        voter_network = deepcopy(self.network if network is None else network)
        voter_network.attributes[-1]["preferences"] = {
            "mean": jnp.asarray(preference_means),
            "precision": jnp.asarray(preference_precisions),
        }
        for input_node_index in voter_network.input_idxs:
            value_parent_indices = voter_network.edges[input_node_index].value_parents
            for value_parent_index in value_parent_indices or ():
                voter_network.attributes[value_parent_index]["tonic_volatility"] = (
                    jnp.asarray(tonic_volatility)
                )
        return voter_network.attributes

    def initialize_population(self, population: Population) -> BeliefState:
        """Create initial states with a leading voter axis on every array."""
        return vmap(self.initialize_state)(
            population.voter_means,
            population.voter_precisions,
            population.voter_volatilities,
        )

    def update(
        self,
        state: BeliefState,
        observations: ArrayLike,
        *,
        network: Network | None = None,
    ) -> tuple[BeliefState, BeliefTrajectories]:
        """Continue agent's inference.

        Parameters
        ----------
        state : dict
            Attributes from initialization or a previous update.
        observations : Array, shape (steps, preferences)
            New observations.
        network : Network, optional
            Custom template matching the state. Defaults to this model's network.

        Returns
        -------
        state, trajectories : tuple of pytrees
            Updated state and trajectories.
        """
        agent_network = deepcopy(self.network if network is None else network)
        agent_network.attributes = deepcopy(state)
        agent_network.input_data(input_data=jnp.asarray(observations))
        return agent_network.last_attributes, agent_network.node_trajectories

    def update_batch(
        self,
        states: BeliefState,
        observations: ArrayLike,
        *,
        shared_observations: bool = True,
    ) -> tuple[BeliefState, BeliefTrajectories]:
        """Continue agents' inference using ``vmap``.

        Parameters
        ----------
        states : dict
            State pytree.
        observations : Array
            Shape ``(steps, preferences)`` when shared, or
            ``(agents, steps, preferences)`` when individual.
        shared_observations : bool
            Whether every agent receives the same observations. Defaults to True.
            Treat this as a static argument when using ``jax.jit``.

        Returns
        -------
        states, trajectories : tuple of pytrees
            Updated states and this chunk's trajectories, both with a leading
            agent axis. Inputs and the model's network remain unchanged.
        """
        observation_axis = None if shared_observations else 0
        return vmap(self.update, in_axes=(0, observation_axis))(states, observations)

    def run_single_voter(
        self,
        preference_means: ArrayLike,
        preference_precisions: ArrayLike,
        tonic_volatility: ArrayLike,
        observations: ArrayLike,
        network: Network | None = None,
    ) -> tuple[BeliefState, BeliefTrajectories]:
        """Initialize one agent and run inference.

        Parameters
        ----------
        preference_means, preference_precisions : Array, shape (preferences,)
            Agent preferences stored in the global metadata for vote read-out.
        tonic_volatility : Array, scalar
            Tonic volatility of each input node's value parent.
        observations : Array, shape (steps, preferences)
            New observations.
        network : Network, optional
            Custom template matching the state. Defaults to this model's network.

        Returns
        -------
        state, trajectories : tuple of pytrees
            Updated state and trajectories.

        """
        state = self.initialize_state(
            preference_means,
            preference_precisions,
            tonic_volatility,
            network=network,
        )
        return self.update(state, observations, network=network)

    def run(self, population: Population, observations: ArrayLike) -> dict[str, Any]:
        """Initialize and infer.

        Parameters
        ----------
        population : Population
            Preferences and tonic volatilities.
        observations : ArrayLike
            Shared ``(steps, preferences)`` or individual
            ``(voters, steps, preferences)`` observations.

        Returns
        -------
        dict
            ``last_attributes`` and ``node_trajectories`` contain the HGF results
            with an added leading voter axis. ``preferences_idx`` contains the
            input node indices used by the environment and plotting functions.
        """
        states = self.initialize_population(population)
        observations = jnp.asarray(observations)
        last_attributes, node_trajectories = self.update_batch(
            states, observations, shared_observations=observations.ndim == 2
        )
        return {
            "last_attributes": last_attributes,
            "node_trajectories": node_trajectories,
            "preferences_idx": list(self.network.input_idxs),
        }
