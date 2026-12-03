from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Agent:
    """Base data class for standalone agents.

    This class provides the basic structure for any agent.

    Attributes
    ----------
    id :
        The agent's unique identifier.
    """

    id: int


@dataclass
class Voter(Agent):
    """Represents a voter agent.

    Attributes
    ----------
    id :
        The agent's unique identifier.
    preferences :
        The voter's preferences, typically containing 'mean' and
        'precision' vectors.
    tonic_volatility :
        A parameter representing the voter's baseline level of choice volatility.
    perceived_outcome :
        The voter's perception of the election outcome, used for Theory of Mind,
        by default None.
    vote_round_1 :
        The voter's choice in the first round of voting, by default an empty list.
    vote_round_2 :
        The voter's choice in the second round of voting, by default an empty list.
    softmax_probs_1 :
        The softmax probabilities for the first round of voting.
    softmax_probs_2 :
        The softmax probabilities for the second round of voting.
    dissatisfactions :
        The voter's dissatisfaction levels.
    trajectory :
        The voter's trajectory data, by default None.
    observation:
        The voter's observation data, by default None.
    """

    # Initialization
    preferences: dict[str, Any]
    tonic_volatility: float

    # Attribute for Theory of Mind
    perceived_outcome: np.ndarray | None = None

    vote_round_1: list[int] | None = field(default_factory=list)
    vote_round_2: list[int] | None = field(default_factory=list)
    softmax_probs_1: list[float] = field(default_factory=list)
    softmax_probs_2: list[float] = field(default_factory=list)
    dissatisfactions: list[float] = field(default_factory=list)
    # Optional data on standalone records.
    trajectory: Any | None = None
    observation: Any | None = None


@dataclass
class Candidate(Agent):
    """Represents a candidate agent who can be elected.

    Attributes
    ----------
    id :
        The agent's identifier.
    policy :
        The candidate's policy including 'mean' and
        'precision' vectors.
    vote_count :
        Counter for votes.
    """

    policy: dict[str, Any]

    # State attribute with a default value
    vote_count: int = 0
