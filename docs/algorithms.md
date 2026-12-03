# Core Algorithms

#Algorithm
## Decision Making Models

### HGF Model

Each agent $i$ anticipates the future under each candidate $c$ by combining its
current belief with the candidate's offer, then evaluates how far that
anticipated future lies from its preferred outcome.

#### Inputs
* **Agent Preferences ($p_i$)**: Target distribution ($\mu_{pref}, \pi_{pref}$).
* **Agent Beliefs ($q_i$)**: Current belief about the world ($\mu_{belief}, \pi_{belief}$).
* **Candidate Offers ($o_c$)**: Proposal distribution ($\mu_{cand}, \pi_{cand}$).

#### Algorithm
1. **Anticipate the future**:
Fuse the belief with the candidate's offer (precision-weighted Gaussian product).
$$\tilde{q}_{i,c}(x) \propto q_i(x)\, o_c(x)$$
$$\tilde{\pi}_{i,c} = \pi_{belief} + \pi_{cand}, \qquad
\tilde{\mu}_{i,c} = \frac{\pi_{belief}\,\mu_{belief} + \pi_{cand}\,\mu_{cand}}{\tilde{\pi}_{i,c}}$$
See `_fuse_belief_candidate` in `eci.decision.utilities`.

2. **Evaluate (dissatisfaction)**:
Cross-entropy of the anticipated future relative to the preference, summed
across dimensions.
$$D_{i,c} = H(\tilde{q}_{i,c}, p_i) = D_{KL}(\tilde{q}_{i,c} \parallel p_i) + H(\tilde{q}_{i,c})$$
The KL term is the *risk* (distance of the anticipated future from the
preference); the entropy term is the *ambiguity* (uncertainty of that future).
Lower $D$ is better. See `_get_expected_free_energy`.

3. **Generate Selection Probabilities (Softmax)**:
$$P(\text{vote}_i = c) = \frac{e^{-\gamma D_{i,c}}}{\sum_j e^{-\gamma D_{i,j}}}$$
where $\gamma$ is the inverse temperature.

4. **Sample Vote**:
$$v_i \sim \text{Categorical}(P(\text{vote}_i))$$

---
