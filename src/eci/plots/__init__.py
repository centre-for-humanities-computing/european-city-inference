from eci.plots._context import STYLE
from eci.plots.belief import (
    animate_belief_trajectory,
    plot_belief_trajectory,
    plot_belief_vote_evolution,
)
from eci.plots.preference import plot_preference, plot_vote_shares
from eci.plots.voting import (
    compute_vote_shares,
    plot_voting_metrics,
    plot_voting_system_comparison,
    vote_results_to_share_df,
)
from eci.plots.winners import (
    _bootstrap_proportion_ci as _bootstrap_proportion_ci,
)
from eci.plots.winners import (
    plot_winner_distribution,
    plot_winner_distribution_grouped,
    plurality_results_to_share_df,
)

__all__ = [
    # context
    "STYLE",
    # preference
    "plot_preference",
    "plot_vote_shares",
    # belief
    "plot_belief_trajectory",
    "animate_belief_trajectory",
    "plot_belief_vote_evolution",
    # winners
    "plurality_results_to_share_df",
    "plot_winner_distribution",
    "plot_winner_distribution_grouped",
    # voting
    "compute_vote_shares",
    "vote_results_to_share_df",
    "plot_voting_system_comparison",
    "plot_voting_metrics",
]
