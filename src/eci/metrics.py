import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def compute_metrics(
    softmax_probs: jax.Array,
    winner: int | jax.Array,
) -> dict[str, jax.Array]:
    """
    Compute winner satisfaction and voting efficiency.

    Parameters
    ----------
    softmax_probs : jax.Array
        Voting probabilities with shape (n_agents, n_candidates).
    winner : int or jax.Array
        Index of the elected candidate.

    Returns
    -------
    dict[str, jax.Array]
        winner_satisfaction : jax.Array
            Mean voting probability of the elected candidate.
        vote_efficiency : jax.Array
            Ratio between the winner's satisfaction and the
            maximum achievable mean satisfaction.
            A value of 1 indicates an optimal winner.
    """
    # Compute the mean preference for each candidate.
    mean_utilities = jnp.mean(softmax_probs, axis=0)

    # Retrieve the elected candidate's mean preference.
    winner_satisfaction = mean_utilities[winner]

    # Find the maximum achievable mean preference.
    optimal_satisfaction = jnp.max(mean_utilities)

    # Compute efficiency relative to the optimal candidate.
    vote_efficiency = winner_satisfaction / optimal_satisfaction

    return {
        "winner_satisfaction": winner_satisfaction,
        "vote_efficiency": vote_efficiency,
    }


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
