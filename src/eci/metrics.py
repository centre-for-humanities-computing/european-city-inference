import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def compute_metrics(
    candidate_utilities: jax.Array,
    votes: int | jax.Array,
    winner: int | jax.Array | None = None,
) -> dict[str, jax.Array]:
    """Compute aggregate utility scores, or the legacy two-argument metrics.

    Parameters
    ----------
    candidate_utilities : jax.Array
        Scores shaped (voters, candidates). In the legacy two-argument call,
        these are probabilities and the second argument is the winner index.
    votes : int or jax.Array
        Vote allocations shaped (voters, candidates), or legacy winner index.
    winner : int or jax.Array, optional
        Winner index. Supply this for the aggregate utility interface.

    Returns
    -------
    dict[str, jax.Array]
        Winner satisfaction sums winner utilities over voters. Vote efficiency
        sums each voter's allocation-weighted utility; abstentions contribute
        zero. Negative scores and voted negative infinities retain their meaning.
        The legacy call returns mean winner probability and its ratio to the
        best mean candidate probability instead. Do not compare these scales.
    """
    if winner is None:
        mean_probabilities = jnp.mean(candidate_utilities, axis=0)
        satisfaction = mean_probabilities[votes]
        return {
            "winner_satisfaction": satisfaction,
            "vote_efficiency": satisfaction / jnp.max(mean_probabilities),
        }
    allocations = jnp.asarray(votes)
    totals = allocations.sum(axis=1)
    selected_utilities = jnp.where(allocations != 0, candidate_utilities, 0.0)
    per_voter = (allocations * selected_utilities).sum(axis=1) / jnp.where(
        totals > 0, totals, 1
    )
    return {
        "winner_satisfaction": candidate_utilities[:, winner].sum(),
        "vote_efficiency": per_voter.sum(),
    }


def batch_compute_metrics(simulation_results: dict) -> pd.DataFrame:
    """Summarize batched voting arrays or a dictionary keyed by simulation ID.

    Parameters
    ----------
    simulation_results : dict
        Results from Environment.simulate_batch, or individual result mappings.
        Uses candidate_utilities, votes_matrix, and winner_index (legacy: winner).

    Returns
    -------
    pandas.DataFrame
        Utility metrics with simulation identifiers in their original order.
    """
    columns = ["winner_satisfaction", "vote_efficiency", "simulation_id"]
    if not simulation_results:
        return pd.DataFrame(columns=columns)
    if "candidate_utilities" in simulation_results:
        results = simulation_results
        winners = (
            results["winner_index"] if "winner_index" in results else results["winner"]
        )
        metrics = jax.vmap(compute_metrics)(
            results["candidate_utilities"], results["votes_matrix"], winners
        )
        return pd.DataFrame(
            {
                **{name: np.asarray(value) for name, value in metrics.items()},
                "simulation_id": np.arange(len(winners)),
            }
        )[columns]
    rows = []
    for identifier, result in simulation_results.items():
        metrics = compute_metrics(
            result["candidate_utilities"],
            result["votes_matrix"],
            result.get("winner_index", result.get("winner")),
        )
        rows.append(
            {
                **{name: float(value) for name, value in metrics.items()},
                "simulation_id": identifier,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def plot_election_metrics(
    metrics: dict[str, jax.Array],
    softmax_probs: jax.Array,
    winner: int | jax.Array,
) -> tuple[Figure, Axes]:
    """
    Plot vote shares and mean preferences for each candidate.

    Parameters
    ----------
    metrics : dict[str, jax.Array]
        Election metrics, including vote_efficiency
        and vote_share.
    softmax_probs : jax.Array
        Voting probabilities with shape (n_agents, n_candidates).
    winner : int or jax.Array
        Index of the elected candidate.

    Returns
    -------
    tuple[Figure, Axes]
        Matplotlib figure and axes.
    """
    # Compute mean preferences and retrieve vote shares.
    mean_preferences = np.asarray(softmax_probs).mean(axis=0)
    vote_share = np.asarray(metrics["vote_share"])

    # Identify elected and optimal candidates.
    winner = int(winner)
    optimal = int(np.argmax(mean_preferences))

    # Prepare plot.
    x = np.arange(len(mean_preferences))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 4))

    # Plot vote shares and mean preferences.
    ax.bar(
        x - width / 2,
        vote_share,
        width,
        color="steelblue",
        label="Vote share",
    )

    ax.bar(
        x + width / 2,
        mean_preferences,
        width,
        color="darkorange",
        label="Mean preference",
    )

    # Highlight elected and optimal candidates.
    labels = [
        f"Candidate {i}"
        + (" (winner)" if i == winner else "")
        + (" (optimal)" if i == optimal else "")
        for i in x
    ]

    # Configure plot style.
    ax.set(
        title=f"Voting efficiency: {float(metrics['vote_efficiency']):.2%}",
        xlabel="Candidates",
        ylabel="Proportion",
        xticks=x,
        xticklabels=labels,
        ylim=(0, 1),
    )

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

    ax.legend(frameon=False)
    fig.tight_layout()

    return fig, ax
