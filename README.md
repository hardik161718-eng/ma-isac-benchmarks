# ma-isac-benchmarks
# Compares classical/baseline optimization (e.g., alternating optimization, grid/search baselines) against fast neural/ML surrogates for movable antenna positions + ISAC trade-offs, with reproducible runtime and accuracy metrics.

# Device: cuda | Config: toy_2d.yaml
 ## Benchmark Results (`configs/toy_2d.yaml`)

| Method | Setup | True ISAC Score | Search / Opt Time | Training Time | Speedup vs. Baseline |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline Search** | 50,000 candidates | `0.7868` | `1108.65 ms` | — | `1.00x` |
| **Neural Surrogate** | 128 restarts | `0.5964` (`75.8%` of baseline) | `41.31 ms` | `4340.2 ms` | **`26.84x`** |

> *Note: Surrogate optimization achieves a **26.84x** speedup in search/optimization time (`41.31 ms` vs. `1108.65 ms`) while reaching `75.8%` of the 50,000-candidate baseline score on this single-scenario toy run (excluding `4340.2 ms` one-time training time).*
 
## End-to-End Smoke Test (`CUDA (Tesla T4)`)

| Stage / Component | Setup & Metric | Result | Runtime | Notes |
| :--- | :--- | :--- | :---: | :--- |
| **[1/3] Sim-Data** (`ma-isac-sim-data`) | 16x16 grid, 50 scenarios, 32 layouts | `29.6 KB` (`smoke_ma_isac_grid.npz`) | `8.9 ms` | Saved outside Git via `.gitignore` |
| **[2/3] Benchmark** (`ma-isac-benchmarks`) | Baseline (4,096 cand/scen) vs. Surrogate (32 restarts) | Base: `0.9105` \| Surr: `0.7412` (`81.4%`) | `10.2 ms` base / `333.0 ms` opt (`599.5 ms` train) | Mean across 20 test scenarios |
| **[3/3] Recon** (`reconfig-array-recon`) | 25% sampling (`64/256` grid pts), `FieldMLP` | MSE: `0.713284` \| NMSE: `1.4266` | `342.5 ms` | Full-grid spatial field recovery |
```[cite: 1, 2]


## Benchmark Comparison (`CUDA` Multi-Trial & `CPU`)

### Multi-Trial GPU Comparison (`cuda` · 10 Trials · 100,000 Candidates · Val MSE: `0.012441` · Train Time: `5.57 s`)

| Method | Setup | Mean True Score | Mean Runtime | Speedup / Score Ratio |
| :--- | :--- | :---: | :---: | :---: |
| **Baseline Search** | 100,000 candidates | `0.8513` | `4.32 ms` | `1.00x` |
| **Neural Surrogate** | 256 restarts/starts | `0.5986` (`70.3%` of baseline) | `55.34 ms` | `0.08x` |

### Single-Run CPU Reference (`cpu`)

| Method | Setup | True Score | Runtime | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Baseline Search** | 5,000 samples | `0.7474` | `139.26 ms` | Direct evaluation |
| **Neural Surrogate** | 128 restarts | `0.5005` | `26.20 ms` | Surrogate-guided search |

> *Note: On the 10-trial `cuda` run, the surrogate took `5.57 s` to train (`Val MSE: 0.012441`) and `55.34 ms` mean search time vs. `4.32 ms` for the 100k baseline (`0.08x` search speedup, `70.3%` of baseline mean score).*

## Related Repos
* **[`ma-isac-benchmarks`](https://github.com/hardik161718-eng/ma-isac-benchmarks)**: Compares classical/baseline optimization against neural surrogates for movable-antenna ISAC placement.
* **[`ma-isac-sim-data`](https://github.com/hardik161718-eng/ma-isac-sim-data)**: Generates synthetic single-path and multi-path movable-antenna ISAC spatial grid datasets (`.npz`) outside Git.
* **[`reconfig-array-recon`](https://github.com/hardik161718-eng/reconfig-array-recon)**: Evaluates sparse antenna position sampling against full-grid spatial channel reconstruction.

## Status
* **v0.1:** Core prototype scripts and initial baselines are working across the three repositories, with large datasets and checkpoints excluded via `.gitignore`.
* **Next:** Run an end-to-end smoke test to fill benchmark tables, refine documentation, and share for early feedback.
