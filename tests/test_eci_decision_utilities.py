"""Tests for decision utilities, sampling, and the EFE response function."""

import jax
import jax.numpy as jnp
import pytest

from eci.decision import (
    _compute_belief_preference_kl,
    _compute_candidate_utilities,
    _compute_expected_free_energy,
    _compute_policy_preference_kl,
    _sample_choice,
    response_function_efe,
)
from eci.decision.utilities import _compute_expected_future_belief
from eci.utils import cross_entropy, kl_divergence
from eci.voting import _vote_plurality


@pytest.fixture
def decision_data():
    """Create fresh synthetic distributions for each test requesting this fixture."""
    n_agents = 3
    n_candidates = 2
    n_dim = 2

    return {
        "beliefs": {
            "mean": jnp.zeros((n_agents, n_dim)),
            "precision": jnp.ones((n_agents, n_dim)),
        },
        "preferences": {
            "mean": jnp.zeros((n_agents, n_dim)),
            "precision": jnp.ones((n_agents, n_dim)),
        },
        "candidates": {
            "mean": jnp.zeros((n_candidates, n_dim)),
            "precision": jnp.ones((n_candidates, n_dim)),
        },
    }


@pytest.fixture
def mock_voting_arrays():
    """Create mock arrays mirroring the old `data` dict layout."""
    n_agents = 2
    n_candidates = 2
    n_dim = 3

    return {
        "beliefs_mean": jnp.zeros((n_agents, n_dim)),
        "beliefs_precision": jnp.ones((n_agents, n_dim)),
        "pref_mean": jnp.zeros((n_agents, n_dim)),
        "pref_precision": jnp.ones((n_agents, n_dim)),
        "cand_mean": jnp.zeros((n_candidates, n_dim)),
        "cand_precision": jnp.ones((n_candidates, n_dim)),
    }


@pytest.fixture
def key():
    """Random key for testing."""
    return jax.random.PRNGKey(0)


@pytest.fixture
def four_candidate_data():
    """One voter at -4.5 wanting +6; four candidates ordered worst → best."""
    return {
        "beliefs": {"mean": jnp.array([[-4.5]]), "precision": jnp.array([[1.0]])},
        "preferences": {"mean": jnp.array([[6.0]]), "precision": jnp.array([[1.0]])},
        "candidates": {
            "mean": jnp.array([[-4.5], [-1.5], [1.5], [4.5]]),
            "precision": jnp.ones((4, 1)),
        },
    }


def _efe(data, **kw):
    return _compute_expected_free_energy(
        data["beliefs"]["mean"],
        data["beliefs"]["precision"],
        data["preferences"]["mean"],
        data["preferences"]["precision"],
        data["candidates"]["mean"],
        data["candidates"]["precision"],
        **kw,
    )


def test_sample_choice_shapes():
    """Verifies that the output shapes of _sample_choice are correct."""
    key = jax.random.PRNGKey(42)
    # Preferences for 5 agents and 3 candidates
    preferences = jnp.array(
        [
            [1.0, 2.0, 0.5],
            [0.1, 0.8, 0.1],
            [10.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [-1.0, -2.0, 0.0],
        ]
    )

    vote, softmax_probs = _sample_choice(key, preferences)

    assert vote.shape == (5,)
    assert softmax_probs.shape == (5, 3)
    assert jnp.allclose(jnp.sum(softmax_probs, axis=1), 1.0)


def test_sample_choice_determinism():
    """Verifies that a very high score consistently results in the same choice."""
    key = jax.random.PRNGKey(0)
    preferences = jnp.array([[100.0, 0.0, 0.0]])

    vote, softmax_probs = _sample_choice(key, preferences)

    assert vote[0] == 0
    assert softmax_probs[0, 0] > 0.99


def test_compute_candidate_utilities_logic():
    """Verifies the normalized score (belief_gap - cand_gap) / belief_gap.

    Uses non-degenerate beliefs so belief_gap > 0 and the normalization
    is well-defined (the eps guard only kicks in when belief_gap == 0).
    """
    # Beliefs deliberately offset from preferences so KL(belief‖pref) > 0.
    data = {
        "beliefs": {
            "mean": jnp.array([[1.0, 1.0]]),
            "precision": jnp.array([[1.0, 1.0]]),
        },
        "preferences": {
            "mean": jnp.array([[0.0, 0.0]]),
            "precision": jnp.array([[1.0, 1.0]]),
        },
        "candidates": {
            "mean": jnp.array([[0.0, 0.0], [2.0, 2.0]]),
            "precision": jnp.array([[1.0, 1.0], [1.0, 1.0]]),
        },
    }

    pref_scores, cand_gap, belief_gap = _compute_candidate_utilities(data)

    assert pref_scores.shape == (1, 2)
    assert cand_gap.shape == (1, 2)
    assert belief_gap.shape == (1,)

    # Normalized score = (belief_gap - cand_gap) / belief_gap
    expected_0 = (belief_gap[0] - cand_gap[0, 0]) / belief_gap[0]
    expected_1 = (belief_gap[0] - cand_gap[0, 1]) / belief_gap[0]
    assert jnp.isclose(pref_scores[0, 0], expected_0, atol=1e-5)
    assert jnp.isclose(pref_scores[0, 1], expected_1, atol=1e-5)


def test_compute_candidate_utilities_broadcast():
    """Score normalization broadcasts correctly across agents and candidates."""
    data = {
        "beliefs": {
            "mean": jnp.array([[1.0, 1.0], [2.0, 2.0]]),
            "precision": jnp.array([[1.0, 1.0], [1.0, 1.0]]),
        },
        "preferences": {
            "mean": jnp.array([[0.0, 0.0], [0.0, 0.0]]),
            "precision": jnp.array([[1.0, 1.0], [1.0, 1.0]]),
        },
        "candidates": {
            "mean": jnp.array([[0.5, 0.5], [1.5, 1.5]]),
            "precision": jnp.array([[1.0, 1.0], [1.0, 1.0]]),
        },
    }

    pref_scores, cand_gap, belief_gap = _compute_candidate_utilities(data)

    for i in range(pref_scores.shape[0]):
        for j in range(pref_scores.shape[1]):
            expected = (belief_gap[i] - cand_gap[i, j]) / belief_gap[i]
            assert jnp.isclose(pref_scores[i, j], expected, atol=1e-5)


def test_get_belief_preference_gap_identical(mock_voting_arrays):
    """KL divergence is zero when beliefs and preferences are identical."""
    gaps = _compute_belief_preference_kl(
        mock_voting_arrays["beliefs_mean"],
        mock_voting_arrays["beliefs_precision"],
        mock_voting_arrays["pref_mean"],
        mock_voting_arrays["pref_precision"],
    )

    assert gaps.shape == (2,)  # One gap per agent
    assert jnp.allclose(gaps, 0.0)


def test_get_belief_preference_gap_value_check():
    """With unit precisions, KL per dim is 0.5*(μ_b-μ_p)^2; should sum across dims."""
    gaps = _compute_belief_preference_kl(
        beliefs_mean=jnp.array([[1.0, 1.0]]),
        beliefs_precision=jnp.array([[1.0, 1.0]]),
        preference_mean=jnp.array([[0.0, 0.0]]),
        preference_precision=jnp.array([[1.0, 1.0]]),
    )
    # 0.5 per dimension, summed across 2 dims = 1.0
    assert jnp.isclose(gaps[0], 1.0)


def test_get_pref_candidate_gap_broadcasting(mock_voting_arrays):
    """Every agent is compared against every candidate."""
    gaps = _compute_policy_preference_kl(
        mock_voting_arrays["pref_mean"],
        mock_voting_arrays["pref_precision"],
        mock_voting_arrays["cand_mean"],
        mock_voting_arrays["cand_precision"],
    )

    assert gaps.shape == (2, 2)


def test_get_pref_candidate_gap_values():
    """Verify broadcasting with hand-computed KL values."""
    gaps = _compute_policy_preference_kl(
        preference_mean=jnp.array([[0.0]]),
        preference_precision=jnp.array([[1.0]]),
        policy_mean=jnp.array([[1.0], [2.0]]),
        policy_precision=jnp.array([[1.0], [1.0]]),
    )
    # KL(Preferences || Candidate 1) = 0.5, KL(Preferences || Candidate 2) = 2.0
    assert jnp.allclose(gaps, jnp.array([[0.5, 2.0]]))


class TestFuseBeliefCandidate:
    """The Bayesian update that turns a platform into an expected future world."""

    def test_precisions_add_and_mean_is_precision_weighted(self):
        """Conjugate Gaussian update: precisions add, means average by precision."""
        b_mean = jnp.array([[0.0], [2.0]])
        b_prec = jnp.array([[1.0], [3.0]])
        c_mean = jnp.array([[4.0], [-2.0]])
        c_prec = jnp.array([[1.0], [1.0]])

        mean, prec = _compute_expected_future_belief(b_mean, b_prec, c_mean, c_prec)

        assert mean.shape == (2, 2, 1)
        assert prec.shape == (2, 2, 1)
        # agent 0 (belief 0, precision 1) vs candidate 0 (mean 4, precision 1)
        assert float(prec[0, 0, 0]) == pytest.approx(2.0)
        assert float(mean[0, 0, 0]) == pytest.approx(2.0)  # halfway
        # agent 1 (belief 2, precision 3) vs candidate 1 (mean -2, precision 1)
        assert float(prec[1, 1, 0]) == pytest.approx(4.0)
        assert float(mean[1, 1, 0]) == pytest.approx((2.0 * 3 + -2.0 * 1) / 4)

    def test_fused_world_is_sharper_than_the_belief(self):
        """Combining two sources can only reduce uncertainty."""
        b_prec = jnp.array([[1.0, 2.0]])
        _, prec = _compute_expected_future_belief(
            jnp.zeros((1, 2)), b_prec, jnp.zeros((3, 2)), jnp.full((3, 2), 0.5)
        )
        assert bool(jnp.all(prec > b_prec[:, None, :]))

    def test_vague_candidate_barely_moves_the_world(self):
        """A low-precision platform leaves the belief roughly where it was."""
        b_mean = jnp.array([[0.0]])
        mean, _ = _compute_expected_future_belief(
            b_mean, jnp.array([[10.0]]), jnp.array([[5.0]]), jnp.array([[1e-4]])
        )
        assert float(mean[0, 0, 0]) == pytest.approx(0.0, abs=1e-3)


class TestExpectedFreeEnergy:
    """The risk + ambiguity score of that expected future world."""

    def test_equals_risk_plus_ambiguity(self, four_candidate_data):
        """G = KL(q_future || P) + H(q_future), the cross-entropy decomposition."""
        d = four_candidate_data
        future_mean, future_prec = _compute_expected_future_belief(
            d["beliefs"]["mean"],
            d["beliefs"]["precision"],
            d["candidates"]["mean"],
            d["candidates"]["precision"],
        )
        p_mean = d["preferences"]["mean"][:, None, :]
        p_prec = d["preferences"]["precision"][:, None, :]

        risk = jnp.sum(kl_divergence(future_mean, future_prec, p_mean, p_prec), axis=-1)
        ambiguity = jnp.sum(0.5 * jnp.log(2 * jnp.pi * jnp.e / future_prec), axis=-1)

        assert jnp.allclose(_efe(d), risk + ambiguity, atol=1e-5)

    def test_matches_cross_entropy_of_the_fused_world(self, four_candidate_data):
        """G is exactly H(q_future, P), summed over preference dimensions."""
        d = four_candidate_data
        future_mean, future_prec = _compute_expected_future_belief(
            d["beliefs"]["mean"],
            d["beliefs"]["precision"],
            d["candidates"]["mean"],
            d["candidates"]["precision"],
        )
        expected = jnp.sum(
            cross_entropy(
                future_mean,
                future_prec,
                d["preferences"]["mean"][:, None, :],
                d["preferences"]["precision"][:, None, :],
            ),
            axis=-1,
        )
        assert jnp.allclose(_efe(d), expected, atol=1e-6)

    def test_shape_and_ranking(self, four_candidate_data):
        """Shape is (n_agents, n_candidates) and the closest platform scores best."""
        free_energy = _efe(four_candidate_data)
        assert free_energy.shape == (1, 4)
        # Preference is +6; candidates run -4.5 -> +4.5, so G must decrease.
        assert bool(jnp.all(jnp.diff(free_energy[0]) < 0))
        assert int(jnp.argmin(free_energy[0])) == 3

    def test_sums_over_preference_dimensions(self):
        """A multi-dimensional agent's G is the sum of its per-dimension scores."""
        two_dim = {
            "mean": jnp.array([[0.0, 0.0]]),
            "precision": jnp.array([[1.0, 1.0]]),
        }
        both = _compute_expected_free_energy(
            two_dim["mean"],
            two_dim["precision"],
            jnp.array([[1.0, 3.0]]),
            jnp.ones((1, 2)),
            jnp.array([[0.5, 0.5]]),
            jnp.ones((1, 2)),
        )
        per_dim = [
            _compute_expected_free_energy(
                two_dim["mean"][:, i : i + 1],
                two_dim["precision"][:, i : i + 1],
                jnp.array([[1.0, 3.0]])[:, i : i + 1],
                jnp.ones((1, 1)),
                jnp.array([[0.5, 0.5]])[:, i : i + 1],
                jnp.ones((1, 1)),
            )
            for i in range(2)
        ]
        assert float(both[0, 0]) == pytest.approx(
            float(per_dim[0][0, 0]) + float(per_dim[1][0, 0]), rel=1e-5
        )


class TestResponseFunctionEFE:
    """The precision-weighted softmax vote over the negative EFE scores."""

    def test_return_shapes_and_distribution(self, four_candidate_data, key):
        """Shapes follow the ResponseFunction contract; softmax is a distribution."""
        vote, softmax_probs, utilities, next_key = response_function_efe(
            four_candidate_data, key
        )
        assert vote.shape == (1,)
        assert softmax_probs.shape == (1, 4)
        assert utilities.shape == (1, 4)
        assert jnp.allclose(jnp.sum(softmax_probs, axis=1), 1.0, atol=1e-5)
        assert not jnp.array_equal(jnp.asarray(next_key), jnp.asarray(key))

    def test_utilities_are_negative_gamma_scaled_efe(self, four_candidate_data, key):
        """candidate_utilities are exactly ``-gamma * G(c)``."""
        _, _, utilities, _ = response_function_efe(four_candidate_data, key, gamma=2.5)
        assert jnp.allclose(utilities, -2.5 * _efe(four_candidate_data), atol=1e-5)

    def test_favours_the_lowest_efe_candidate(self, four_candidate_data, key):
        """The modal vote is the candidate minimising Expected Free Energy."""
        _, softmax_probs, _, _ = response_function_efe(four_candidate_data, key)
        assert int(jnp.argmax(softmax_probs[0])) == int(
            jnp.argmin(_efe(four_candidate_data)[0])
        )

    def test_gamma_controls_decisiveness(self, four_candidate_data, key):
        """Decisiveness rises monotonically with gamma; gamma = 0 is uniform."""
        peaks = [
            float(jnp.max(response_function_efe(four_candidate_data, key, gamma=g)[1]))
            for g in (0.0, 0.05, 0.5, 5.0)
        ]
        assert peaks == sorted(peaks)
        # gamma = 0 zeroes every utility, so the vote is exactly uniform.
        assert peaks[0] == pytest.approx(0.25)
        # large gamma commits almost entirely to the lowest-EFE candidate
        assert peaks[-1] > 0.99

    def test_belief_changes_the_ranking(self, four_candidate_data, key):
        """The belief enters through the fusion, so it can move the favourite.

        This is what separates EFE from the direct response functions, where the
        belief only scales decisiveness. A belief pinned hard at -4.5 drags every
        fused world leftward, so the platform nearest the *preference* is no
        longer automatically the one nearest the resulting world.
        """
        far = _efe(four_candidate_data)
        stubborn = {
            **four_candidate_data,
            "beliefs": {
                "mean": jnp.array([[-4.5]]),
                "precision": jnp.array([[50.0]]),
            },
        }
        assert not jnp.allclose(far, _efe(stubborn))
        # A near-immovable belief flattens the differences between platforms.
        assert float(jnp.ptp(_efe(stubborn)[0])) < float(jnp.ptp(far[0]))

    def test_mask_excludes_candidates(self, four_candidate_data, key):
        """A False entry in the mask gets -inf utility and zero probability."""
        mask = jnp.array([True, True, True, False])
        vote, softmax_probs, utilities, _ = response_function_efe(
            four_candidate_data, key, mask
        )
        assert bool(jnp.isneginf(utilities[0, 3]))
        assert float(softmax_probs[0, 3]) == pytest.approx(0.0)
        assert int(vote[0]) != 3

    def test_plugs_into_plurality(self, four_candidate_data, key):
        """Drop-in for the ResponseFunction protocol used by the voting rules."""
        result = _vote_plurality(four_candidate_data, response_function_efe, key)
        assert result["votes_per_candidate"].shape == (4,)
        assert int(result["winner"]) == 3


# Exercises: replace each pytest.skip(...) with setup, a call, and assertions.
# Import the helper you need from eci.decision.utilities when implementing it.
# Existing tests for belief combination, KL, and EFE are grouped above.


def test_compute_belief_preference_kl_uses_correct_direction():
    """Distinguish KL(belief || preference) from the reverse direction.

    Use equal means and unequal positive precisions. Calculate the expected
    value independently, then check _compute_belief_preference_kl against it.
    """
    pytest.skip("TODO: implement this test")


def test_compute_policy_preference_kl_uses_correct_direction():
    """Distinguish KL(policy || preference) from the reverse direction.

    Use one voter and policies with precisions different from the preference.
    Check _compute_policy_preference_kl against hand-calculated values.
    """
    pytest.skip("TODO: implement this test")


def test_compute_policy_preference_cross_entropy_known_value():
    """Check policy cross-entropy against an independently calculated value.

    Start with one voter, one policy, and one dimension. Use unequal means
    and precisions so swapping the distributions changes the answer.
    """
    pytest.skip("TODO: implement this test")


def test_compute_policy_preference_cross_entropy_equals_kl_plus_entropy():
    """Check H(policy, preference) = KL(policy || preference) + H(policy).

    Use multiple preference dimensions. Compute policy entropy analytically
    and sum over dimensions; compare with the cross-entropy and KL helpers.
    """
    pytest.skip("TODO: implement this test")


def test_compute_expected_future_belief_kl_known_value():
    """Check future-belief KL against an independent numerical example.

    Calculate the combined mean and precision by hand, then its KL relative
    to a different preference. Do not use the fusion helper as the oracle.
    """
    pytest.skip("TODO: implement this test")


def test_compute_expected_future_belief_kl_zero_when_matching_preference():
    """Check that future-belief KL vanishes when both distributions match.

    Choose belief and policy parameters whose combined mean AND precision
    equal those of the preference. Check the result with a numeric tolerance.
    """
    pytest.skip("TODO: implement this test")


def test_compute_expected_future_belief_distinct_axis_sizes():
    """Check voter-policy broadcasting with distinct sizes for every axis.

    Use 2 voters, 3 policies, and 4 dimensions with distinct parameter values.
    Check both output shapes and selected voter-policy pairs by hand.
    """
    pytest.skip("TODO: implement this test")


def test_compute_candidate_utilities_matches_hand_calculated_values(decision_data):
    """Check all three outputs against values independent of the implementation.

    Adapt decision_data so belief-preference KL is nonzero and policies have
    different distances. Compute both KL arrays and normalized utilities by
    hand; do not derive expected utilities from the function's returned KLs.
    """
    pytest.skip("TODO: implement this test")
