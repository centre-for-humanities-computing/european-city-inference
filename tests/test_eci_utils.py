import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eci.maths import cross_entropy, kl_divergence
from eci.observations import generate_observations


class TestKLDivergence:
    """Tests for the kl_divergence function."""

    def test_kl_divergence_identical(self):
        """KL divergence between identical distributions should be 0."""
        mean = jnp.array([1.0, 2.0])
        prec = jnp.array([1.0, 1.0])

        # When P == Q, KL(P||Q) = 0
        kl = kl_divergence(mean, prec, mean, prec)
        assert jnp.allclose(kl, 0.0)

    def test_kl_divergence_known_values(self):
        """Test against manual calculation."""
        m_pref = jnp.array([0.0])
        p_pref = jnp.array([1.0])  # var = 1

        m_belief = jnp.array([1.0])
        p_belief = jnp.array([1.0])  # var = 1

        kl = kl_divergence(m_pref, p_pref, m_belief, p_belief)
        assert jnp.isclose(kl, 0.5)

    def test_kl_divergence_broadcasting(self):
        """Ensure the function handles array broadcasting correctly."""
        m_pref = jnp.array([[0.0], [10.0]])  # Shape (2, 1)
        p_pref = jnp.array([[1.0], [1.0]])

        m_belief = jnp.array([0.0])  # Shape (1,)
        p_belief = jnp.array([1.0])

        kl = kl_divergence(m_pref, p_pref, m_belief, p_belief)

        assert kl.shape == (2, 1)
        assert jnp.isclose(kl[0], 0.0)
        assert kl[1] > 0.0


class TestCrossEntropy:
    """Tests for the cross_entropy function."""

    def test_cross_entropy_minus_kl_is_entropy(self):
        """H(q, p) - KL(q || p) equals the differential entropy of q."""
        m_q, p_q = jnp.array([0.3]), jnp.array([2.0])
        m_p, p_p = jnp.array([0.7]), jnp.array([1.5])
        ce = cross_entropy(m_q, p_q, m_p, p_p)
        kl = kl_divergence(m_q, p_q, m_p, p_p)
        entropy_q = 0.5 * (jnp.log(2 * jnp.pi) + 1.0 - jnp.log(p_q))
        assert jnp.allclose(ce - kl, entropy_q)

    def test_cross_entropy_self_is_entropy(self):
        """H(q, q) equals the entropy of q, since KL(q || q) = 0."""
        m, p = jnp.array([1.0]), jnp.array([3.0])
        ce = cross_entropy(m, p, m, p)
        entropy = 0.5 * (jnp.log(2 * jnp.pi) + 1.0 - jnp.log(p))
        assert jnp.allclose(ce, entropy)

    def test_cross_entropy_broadcasting(self):
        """Broadcasting follows the same rules as kl_divergence."""
        m_q = jnp.array([[0.0], [10.0]])
        p_q = jnp.array([[1.0], [1.0]])
        m_p, p_p = jnp.array([0.0]), jnp.array([1.0])
        ce = cross_entropy(m_q, p_q, m_p, p_p)
        assert ce.shape == (2, 1)


class TestDataGeneration:
    """Tests for stable observations and permanent shocks."""

    def test_stable_observations_sample_the_baseline_distribution(self):
        """Stable observations fluctuate around the same baseline throughout."""
        observations = generate_observations(
            n_steps=30, nodes=2, shock=False, key=jax.random.key(123)
        )
        expected_observations = jax.random.beta(
            jax.random.key(123), 15.0, 1.0, shape=(30, 2)
        )
        np.testing.assert_array_equal(observations, expected_observations)
        assert np.ptp(observations) > 0

    def test_shock_changes_distribution_at_one_third_and_persists(self):
        """The baseline is shared before the shock; the new distribution persists."""
        stable = generate_observations(
            n_steps=90, nodes=200, shock=False, key=jax.random.key(123)
        )
        shocked = generate_observations(
            n_steps=90,
            nodes=200,
            shock=True,
            shock_start=30,
            shock_end=90,
            key=jax.random.key(123),
        )
        np.testing.assert_array_equal(shocked[:30], stable[:30])
        assert np.mean(shocked[:30]) == pytest.approx(15 / 16, abs=0.02)
        assert np.mean(shocked[30:60]) == pytest.approx(0.5, abs=0.02)
        assert np.mean(shocked[60:]) == pytest.approx(0.5, abs=0.02)

    @pytest.mark.parametrize("shock", [False, True])
    def test_generate_observations_shape_bounds_and_scaling(self, shock):
        """Rescaling preserves the sampled signal and the requested dimensions."""
        unit_observations = generate_observations(
            n_steps=20, nodes=3, shock=shock, key=jax.random.key(42)
        )
        observations = generate_observations(
            n_steps=20,
            nodes=3,
            shock=shock,
            lower_bound=-5.0,
            upper_bound=5.0,
            key=jax.random.key(42),
        )
        assert observations.shape == (20, 3)
        assert np.all((observations >= -5.0) & (observations <= 5.0))
        np.testing.assert_allclose(observations, -5 + 10 * unit_observations)

    @pytest.mark.parametrize("shock", [False, True])
    def test_generate_observations_reproducibility(self, shock):
        """The same key reproduces the observations for either case."""
        first_observations = generate_observations(
            n_steps=10, nodes=2, shock=shock, key=jax.random.key(123)
        )
        second_observations = generate_observations(
            n_steps=10, nodes=2, shock=shock, key=jax.random.key(123)
        )
        np.testing.assert_array_equal(first_observations, second_observations)

    @pytest.mark.parametrize("number_of_steps", [0, 1, 2])
    @pytest.mark.parametrize("shock", [False, True])
    def test_short_observation_streams(self, number_of_steps, shock):
        """Empty and short streams preserve their shape without invalid indexing."""
        observations = generate_observations(
            n_steps=number_of_steps, nodes=2, shock=shock, key=jax.random.key(42)
        )
        assert observations.shape == (number_of_steps, 2)
        assert np.isfinite(observations).all()

    def test_reversed_observation_bounds_are_rejected(self):
        """An inverted output range is a configuration error."""
        with pytest.raises(ValueError, match="lower bound"):
            generate_observations(
                n_steps=10,
                nodes=2,
                key=jax.random.key(0),
                lower_bound=5.0,
                upper_bound=-5.0,
            )

    @pytest.mark.parametrize("shock", [False, True])
    def test_jit_accepts_a_dynamic_shock_flag(self, shock):
        """Compiled generation accepts a traced shock flag and returns JAX arrays."""
        compiled_generator = jax.jit(
            generate_observations,
            static_argnames=("n_steps", "nodes", "lower_bound", "upper_bound"),
        )
        key = jax.random.key(42)
        observations = compiled_generator(
            n_steps=12,
            nodes=2,
            key=key,
            shock=jnp.asarray(shock),
            lower_bound=-5.0,
            upper_bound=5.0,
        )
        expected_observations = generate_observations(
            n_steps=12, nodes=2, key=key, shock=shock, lower_bound=-5.0, upper_bound=5.0
        )
        assert isinstance(observations, jax.Array)
        np.testing.assert_allclose(
            observations, expected_observations, rtol=1e-5, atol=1e-6
        )

    def test_vmap_generates_distinct_streams_from_split_keys(self):
        """Independent keys can be batched into distinct observation streams."""
        keys = jax.random.split(jax.random.key(42), 3)
        observations = jax.vmap(
            lambda key: generate_observations(n_steps=12, nodes=2, key=key, shock=True)
        )(keys)
        assert observations.shape == (3, 12, 2)
        assert not jnp.array_equal(observations[0], observations[1])
        assert jnp.all((observations >= 0) & (observations <= 1))
