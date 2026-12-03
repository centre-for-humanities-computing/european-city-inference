from eci.decision.response import (
    ResponseFunction,
    response_function_efe,
    response_function_kl,
    response_function_logpdf,
    response_function_random,
)
from eci.decision.sampling import sample_choice, sample_from_utilities
from eci.decision.scoring import (
    ScoringFn,
    score_absolute,
    score_inverted,
    score_normalized,
    score_product,
)
from eci.decision.types import ElectionData, GaussianParameters, ResponseResult
from eci.decision.utilities import (
    compute_belief_preference_divergence,
    compute_candidate_preference_cross_entropy,
    compute_candidate_preference_divergence,
    compute_candidate_utilities,
    compute_expected_free_energy,
)

__all__ = [
    # Scoring strategies
    "ScoringFn",
    "score_normalized",
    "score_absolute",
    "score_inverted",
    "score_product",
    # Shared data contracts
    "GaussianParameters",
    "ElectionData",
    "ResponseResult",
    # Utilities
    "compute_candidate_utilities",
    "compute_belief_preference_divergence",
    "compute_candidate_preference_divergence",
    "compute_candidate_preference_cross_entropy",
    "compute_expected_free_energy",
    # Sampling
    "sample_choice",
    "sample_from_utilities",
    # Response functions + Protocol
    "ResponseFunction",
    "response_function_kl",
    "response_function_efe",
    "response_function_logpdf",
    "response_function_random",
]
