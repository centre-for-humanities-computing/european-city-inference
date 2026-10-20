import jax
import jax.numpy as jnp


def generate_observations(
    number_of_steps: int,
    number_of_nodes: int,
    *,
    key: jax.Array,
    shock: bool = False,
    observation_range: tuple[float, float] = (0.0, 1.0),
) -> jax.Array:
    """Generate an array of observations.

    Parameters
    ----------
    number_of_steps, number_of_nodes : int
        Number of time steps and independent observation channels.
    key : jax.Array
        JAX random key. Use a new key for each independent observation stream.
    shock : bool, optional
        If True, switch from Beta(15, 1) to Beta(2, 2) at
        ``number_of_steps // 3``. Otherwise use Beta(15, 1) throughout.
    observation_range : tuple of float, optional
        Lower and upper output bounds.

    Returns
    -------
    observations : jax.Array
        Array of observation shape (number_of_steps, number_of_nodes).
    """
    lower_bound, upper_bound = observation_range
    if lower_bound > upper_bound:
        raise ValueError("The observation lower bound must not exceed the upper bound")

    shock_active = shock & (
        jnp.arange(number_of_steps)[:, None] >= number_of_steps // 3
    )
    alpha = jnp.where(shock_active, 2.0, 15.0)
    beta = jnp.where(shock_active, 2.0, 1.0)
    observations = jax.random.beta(
        key, alpha, beta, shape=(number_of_steps, number_of_nodes)
    )
    return lower_bound + (upper_bound - lower_bound) * observations
