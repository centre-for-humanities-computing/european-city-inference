---
hide:
  - navigation
  - toc
---

Built with [JAX](https://docs.jax.dev/) for hardware-accelerated simulation, PySocialSim keeps how agents **learn** separate from how they **decide**, so the two can be combined freely.

You can already study how agents with the same beliefs behave under different decision rules. Varying how agents update their beliefs while keeping their decision rule fixed is planned: today agents learn with a hierarchical Gaussian filter. Planned support for communication will let agents exchange signals and develop shared conventions.

## Modules

<div class="grid cards" markdown>

-   :material-vote:{ .lg .middle } **ECI · Elections**

    ---
    European City Inference: voters with hierarchical Bayesian beliefs choose between candidates under plurality, quadratic, Borda or majority-judgment voting.

    [:octicons-arrow-right-24: Start with the tutorials](tutorials/tutorial_1_decision_making.md)

-   :material-forum-outline:{ .lg .middle } **Communication**

    ---
    Agents that exchange signals and develop shared conventions.

    *Planned*

</div>

## Install

Get up and running using `make` and [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/centre-for-humanities-computing/european-city-inference.git
cd european-city-inference
make install
```

## Explore ECI

<div class="grid cards" markdown>

-   :material-school:{ .lg .middle } **Tutorials**

    ---
    Notebooks that walk through agent decision making, the voting systems and the environment dynamics.

    [:octicons-arrow-right-24: Start here](tutorials/tutorial_1_decision_making.md)

-   :material-function-variant:{ .lg .middle } **Algorithms**

    ---
    The math: belief updating, KL dissatisfaction, scoring, vote aggregation.

    [:octicons-arrow-right-24: How it works](algorithms.md)

-   :material-code-json:{ .lg .middle } **API Reference**

    ---
    Full module and function documentation for developers.

    [:octicons-arrow-right-24: Browse the API](api.md)

-   :material-book-open-page-variant:{ .lg .middle } **Glossary**

    ---
    The terms used across the library, in plain words.

    [:octicons-arrow-right-24: Definitions](glossary.md)

</div>
