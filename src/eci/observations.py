import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def generate_observations(
    key: jax.Array,
    n_steps: int = 1000,
    nodes: int = 1,
    shock: bool = True,
    shock_start: int = 300,
    shock_end: int = 600,
    normal_mean: float = 15 / 16,
    shock_mean: float = 0.5,
    normal_concentration: float = 16.0,
    shock_concentration: float = 4.0,
    lower_bound: float = 0.0,
    upper_bound: float = 1.0,
) -> jax.Array:
    """
    Generate beta-distributed observations with an optional shock.

    The mean and concentration can be adjusted independently
    for normal and shock conditions. Higher concentration
    produces lower variance for a fixed mean.

    Parameters
    ----------
    key : jax.Array
        JAX random key.
    n_steps : int
        Number of time steps.
    nodes : int
        Number of nodes to simulate.
    shock : bool
        Whether to activate the shock.
    shock_start : int
        First time step of the shock (inclusive).
    shock_end : int
        Last time step of the shock (exclusive).
    normal_mean : float
        Mean of the beta distribution in normal conditions.
    shock_mean : float
        Mean of the beta distribution during the shock.
    normal_concentration : float
        Concentration in normal conditions.
    shock_concentration : float
        Concentration during the shock.
    lower_bound : float
        Minimum observation value.
    upper_bound : float
        Maximum observation value.

    Returns
    -------
    jax.Array
        Observations with shape (n_steps, nodes).
    """
    if lower_bound > upper_bound:
        raise ValueError("The lower bound must not exceed the upper bound")
    # The extra dimension allows broadcasting across multiple nodes.
    time = jnp.arange(n_steps)[:, None]

    # Identify time steps during which the shock is active.
    shock_active = shock & (time >= shock_start) & (time < shock_end)

    # Select the mean of the beta distribution at each time step.
    mean = jnp.where(
        shock_active,
        shock_mean,
        normal_mean,
    )

    # Select the concentration parameter at each time step.
    concentration = jnp.where(
        shock_active,
        shock_concentration,
        normal_concentration,
    )

    # Convert mean and concentration into beta distribution parameters.
    # Expected value: E[X] = alpha / (alpha + beta) = mean
    # Variance: Var[X] = mean * (1 - mean) / (concentration + 1)
    alpha = mean * concentration
    beta = (1.0 - mean) * concentration

    # Generate independent random observations from the beta distribution.
    # across nodes to produce an array of shape (n_steps, nodes).
    observations = jax.random.beta(
        key,
        alpha,
        beta,
        shape=(n_steps, nodes),
    )

    # Rescale observations from [0, 1] to [lower_bound, upper_bound].
    return lower_bound + (upper_bound - lower_bound) * observations


def plot_observations(
    observations: jax.Array,
    node: int = 0,
    lower_bound: float = 0.0,
    upper_bound: float = 1.0,
) -> tuple[Figure, Axes]:
    """
    Plot the observations.

    Parameters
    ----------
    observations : jax.Array
        Observations with shape (n_steps, nodes).
    node : int
        Index of the node to plot.
    lower_bound : float
        Minimum value of the y-axis.
    upper_bound : float
        Maximum value of the y-axis.

    Returns
    -------
    tuple[Figure, Axes]
        Matplotlib figure and axes.
    """
    values = np.asarray(observations)[:, node]
    time_steps = np.arange(len(values))

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.scatter(
        time_steps,
        values,
        s=10,
        c="gray",
        alpha=0.3,
        label="Observations",
    )

    ax.set(
        title=f"Evolution of observations - Node {node}",
        xlabel="Steps",
        ylabel="Observation",
        ylim=(lower_bound, upper_bound),
    )

    ax.legend(loc="upper left")
    fig.tight_layout()

    return fig, ax
