from eci.decision.types import GaussianParameters
from eci.environment import Environment


def get_voter_trajectory_data(
    env: Environment, beliefs: GaussianParameters, voter_id: int = 0, pref_idx: int = 0
) -> dict:
    """Keyword arguments for ``plot_belief_trajectory`` for one voter.

    ``beliefs`` is ``infer(env, ...)["beliefs"]`` with shape
    ``(steps, voters, preferences)``.
    """
    observations = env.observations
    if observations.ndim == 3:
        observations = observations[voter_id]
    population = env.population
    return {
        "expected_mean": beliefs["mean"][:, voter_id, pref_idx],
        "expected_precision": beliefs["precision"][:, voter_id, pref_idx],
        "observations": observations[:, pref_idx],
        "preference_params": (
            population.voter_means[voter_id, pref_idx],
            population.voter_precisions[voter_id, pref_idx],
        ),
        "title_suffix": f"for Voter {voter_id}",
    }
