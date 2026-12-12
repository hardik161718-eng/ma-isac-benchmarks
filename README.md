# ma-isac-benchmarks
# Compares classical/baseline optimization (e.g., alternating optimization, grid/search baselines) against fast neural/ML surrogates for movable antenna positions + ISAC trade-offs, with reproducible runtime and accuracy metrics.

# Device: cuda | Config: toy_2d.yaml
 Baseline (50000 cand) -> Score: 0.7868 | Time: 1108.65 ms
 Surrogate (128 restarts) -> Score: 0.5964 (75.8%) | Opt Time: 41.31 ms | Train Time: 4340.2 ms
 Inference/Search Speedup: 26.84x

# Smoke test
Running smoke test on: CUDA (Tesla T4)

[1/3] Sim-Data OK -> outputs/smoke_ma_isac_grid.npz (29.6 KB) in 8.9 ms
[2/3] Benchmark OK -> Base: 0.9105 (10.2 ms) | Surrogate: 0.7412 (333.0 ms, train 599.5 ms) | Score Ratio: 81.4%
[3/3] Recon (25% obs = 64/256) OK -> MSE: 0.713284 | NMSE: 1.4266 in 342.5 ms

# comparison
Device: cuda | Trials: 10 | Candidates: 100,000
Surrogate Train Time: 5.57 s | Val MSE: 0.012441
Baseline (100k)  -> Mean Score: 0.8513 | Mean Time: 4.32 ms
Surrogate (256s) -> Mean Score: 0.5986 | Mean Time: 55.34 ms
Speedup: 0.08x | Surrogate Score vs Baseline: 70.3%

Device: cpu
Baseline (5,000 samples) -> Score: 0.7474 | Time: 139.26 ms
Surrogate (128 restarts) -> True Score: 0.5005 | Time: 26.20 ms


## Related Repos
* **[`ma-isac-benchmarks`](https://github.com/hardik161718-eng/ma-isac-benchmarks)**: Compares classical/baseline optimization against neural surrogates for movable-antenna ISAC placement.
* **[`ma-isac-sim-data`](https://github.com/hardik161718-eng/ma-isac-sim-data)**: Generates synthetic single-path and multi-path movable-antenna ISAC spatial grid datasets (`.npz`) outside Git.
* **[`reconfig-array-recon`](https://github.com/hardik161718-eng/reconfig-array-recon)**: Evaluates sparse antenna position sampling against full-grid spatial channel reconstruction.

## Status
* **v0.1:** Core prototype scripts and initial baselines are working across the three repositories, with large datasets and checkpoints excluded via `.gitignore`.
* **Next:** Run an end-to-end smoke test to fill benchmark tables, refine documentation, and share for early feedback.
