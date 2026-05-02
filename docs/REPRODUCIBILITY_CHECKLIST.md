# Reproducibility checklist

- [ ] All 17 raw datasets are placed under `data/raw/`.
- [ ] Dataset filenames match the names used in the paper tables.
- [ ] SIR beta columns are consistent across datasets.
- [ ] The beta grid matches the paper: 0.01, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30.
- [ ] Random seed is fixed to 42.
- [ ] Learning-based methods save node-level scores in `results/raw/learning_scores/<method>/<dataset>.csv`.
- [ ] `scripts/run_benchmark.py` completes without unhandled exceptions.
- [ ] `scripts/aggregate_results.py` reproduces the main ranking table.
- [ ] Legacy notebooks are preserved but are not the primary reproduction path.
