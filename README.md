# ma-isac-benchmarks
# Compares classical/baseline optimization (e.g., alternating optimization, grid/search baselines) against fast neural/ML surrogates for movable antenna positions + ISAC trade-offs, with reproducible runtime and accuracy metrics.

## Related Repos
* **[`ma-isac-benchmarks`](https://github.com/hardik161718-eng/ma-isac-benchmarks)**: Compares classical/baseline optimization against neural surrogates for movable-antenna ISAC placement.
* **[`ma-isac-sim-data`](https://github.com/hardik161718-eng/ma-isac-sim-data)**: Generates synthetic single-path and multi-path movable-antenna ISAC spatial grid datasets (`.npz`) outside Git.
* **[`reconfig-array-recon`](https://github.com/hardik161718-eng/reconfig-array-recon)**: Evaluates sparse antenna position sampling against full-grid spatial channel reconstruction.

## Status
* **v0.1:** Core prototype scripts and initial baselines are working across the three repositories, with large datasets and checkpoints excluded via `.gitignore`.
* **Next:** Run an end-to-end smoke test to fill benchmark tables, refine documentation, and share for early feedback.
