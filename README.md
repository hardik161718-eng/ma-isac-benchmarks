# ma-isac-benchmarks
# Compares classical/baseline optimization (e.g., alternating optimization, grid/search baselines) against fast neural/ML surrogates for movable antenna positions + ISAC trade-offs, with reproducible runtime and accuracy metrics.

# Device: cuda | Config: toy_2d.yaml
 ## Benchmark Results (`configs/toy_2d.yaml`)

| Method | Setup | True ISAC Score | Search / Opt Time | Training Time | Speedup vs. Baseline |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline Search** | 50,000 candidates | `0.7868` | `1108.65 ms` | — | `1.00x` |
| **Neural Surrogate** | 128 restarts | `0.5964` (`75.8%` of baseline) | `41.31 ms` | `4340.2 ms` | **`26.84x`** |

> *Note: Surrogate optimization achieves a **26.84x** speedup in search/optimization time (`41.31 ms` vs. `1108.65 ms`) while reaching `75.8%` of the 50,000-candidate baseline score on this single-scenario toy run (excluding `4340.2 ms` one-time training time).*
>
### Multi-Trial GPU Comparison (`cuda`)
*10 Trials · 100,000 Candidates · Val MSE: `0.012441` · One-Time Train Time: `5.57 s`*

| Method | Setup | Mean True Score | Score Ratio | Mean Search Runtime | Search Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline Search** | 100,000 candidates | `0.8513` | `100.0%` | `4.32 ms` | `1.00x` |
| **Neural Surrogate** | 256 restarts | `0.5986` | `70.3%` | `55.34 ms` | `0.08x` |

## Benchmark Comparison (`CUDA` Multi-Trial & `CPU`)

### Single-Run CPU Reference (`cpu`)
*1 Trial · 5,000 Candidates*

| Method | Setup | True Score | Score Ratio | Search Runtime | Search Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Baseline Search** | 5,000 samples | `0.7474` | `100.0%` | `139.26 ms` | `1.00x` |
| **Neural Surrogate** | 128 restarts | `0.5005` | `67.0%` | `26.20 ms` | `5.32x` |

> **Key Takeaway:** On **CPU**, surrogate-guided gradient optimization achieves a **5.32x** runtime speedup (`26.20 ms` vs. `139.26 ms`) at **67.0%** of the baseline score. On **CUDA**, vectorized batch evaluation of 100k candidates (`4.32 ms`) outperforms sequential gradient-descent restarts (`55.34 ms`), highlighting the crossover point where neural surrogates become advantageous (CPU-constrained deployments or higher-dimensional search spaces).

> *Note: On the 10-trial `cuda` run, the surrogate took `5.57 s` to train (`Val MSE: 0.012441`) and `55.34 ms` mean search time vs. `4.32 ms` for the 100k baseline (`0.08x` search speedup, `70.3%` of baseline mean score).*

 
## End-to-End Smoke Test (`CUDA (Tesla T4)`)

| Stage / Component | Setup & Metric | Result | Runtime | Notes |
| :--- | :--- | :--- | :---: | :--- |
| **[1/3] Sim-Data** (`ma-isac-sim-data`) | 16x16 grid, 50 scenarios, 32 layouts | `29.6 KB` (`smoke_ma_isac_grid.npz`) | `8.9 ms` | Saved outside Git via `.gitignore` |
| **[2/3] Benchmark** (`ma-isac-benchmarks`) | Baseline (4,096 cand/scen) vs. Surrogate (32 restarts) | Base: `0.9105` \| Surr: `0.7412` (`81.4%`) | `10.2 ms` base / `333.0 ms` opt (`599.5 ms` train) | Mean across 20 test scenarios |
| **[3/3] Recon** (`reconfig-array-recon`) | 25% sampling (`64/256` grid pts), `FieldMLP` | MSE: `0.713284` \| NMSE: `1.4266` | `342.5 ms` | Full-grid spatial field recovery |
```[cite: 1, 2]




# Related Repos
ma-isac-benchmarks: [https://github.com/](https://github.com/)<hardik161718-eng>/ma-isac-benchmarks
ma-isac-sim-data: [https://github.com/](https://github.com/)<hardik161718-eng>/ma-isac-sim-data
reconfig-array-recon: [https://github.com/](https://github.com/)<hardik161718-eng>/reconfig-array-recon

# Status
v0.1: Core prototype scripts and initial baselines are working across the three repositories, with large datasets and checkpoints excluded via `.gitignore`.
Next: Run an end-to-end smoke test to fill benchmark tables, refine documentation, and share for early feedback.
