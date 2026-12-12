# ma-isac-benchmarks
# Compares classical/baseline optimization (e.g., alternating optimization, grid/search baselines) against fast neural/ML surrogates for movable antenna positions + ISAC trade-offs, with reproducible runtime and accuracy metrics.

# Device: cuda | Config: toy_2d.yaml
# Baseline (50000 cand) -> Score: 0.7868 | Time: 1108.65 ms
# Surrogate (128 restarts) -> Score: 0.5964 (75.8%) | Opt Time: 41.31 ms | Train Time: 4340.2 ms
# Inference/Search Speedup: 26.84x


## Related Repos
* **[`ma-isac-benchmarks`](https://github.com/hardik161718-eng/ma-isac-benchmarks)**: Compares classical/baseline optimization against neural surrogates for movable-antenna ISAC placement.
* **[`ma-isac-sim-data`](https://github.com/hardik161718-eng/ma-isac-sim-data)**: Generates synthetic single-path and multi-path movable-antenna ISAC spatial grid datasets (`.npz`) outside Git.
* **[`reconfig-array-recon`](https://github.com/hardik161718-eng/reconfig-array-recon)**: Evaluates sparse antenna position sampling against full-grid spatial channel reconstruction.

## Status
* **v0.1:** Core prototype scripts and initial baselines are working across the three repositories, with large datasets and checkpoints excluded via `.gitignore`.
* **Next:** Run an end-to-end smoke test to fill benchmark tables, refine documentation, and share for early feedback.
