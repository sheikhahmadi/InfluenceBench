# Repository consolidation status

## Completed

- Consolidated the exploratory notebooks into a standard repository structure.
- Added all 17 benchmark datasets under `data/raw/`.
- Added `data/dataset_manifest.csv` with dataset names, node counts, edge counts, SIR label counts, beta coverage, and loader timing.
- Centralized the benchmark protocol in `configs/benchmark.yaml`.
- Added alternative configurations for computed-only runs and smoke testing.
- Implemented reusable modules for dataset loading, metric computation, method registry, benchmark execution, and result aggregation.
- Preserved the original notebooks under `notebooks/legacy/` and Python exports under `legacy_scripts/`.
- Added documentation for dataset schema and reproducibility.
- Verified the repository structure and registered 19 methods.
- Ran a smoke test over all 17 datasets using `dc` and `h`.

## Remaining before public GitHub release

- Add final precomputed score files for learning-based methods if the full 19-method table must be regenerated from scratch.
- Add the final paper citation, license preference, and DOI/Zenodo badge after acceptance or release.
- Remove or anonymize any author-identifying information if the repository is used for double-blind review.
- Confirm whether large raw Excel datasets should be included directly in GitHub or released through Zenodo/OSF with a download script.


## Final results integrated

- Final long-format metrics: `results/final/all_final_metrics.csv`
- Final Excel workbook: `results/final/benchmark_final_complete.xlsx`
- Learning artifacts: `results/learning_artifacts/`
- Canonical precomputed learning scores: `results/raw/learning_scores/`
