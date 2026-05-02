# Raw benchmark datasets

This directory contains the 17 Excel files used by the benchmark. Each workbook follows the same schema:

- `Sheet1`: undirected edge list with `source_column` and `target_column`.
- `SIR`: node-level SIR influence labels. The columns `Beta_0` ... `Beta_9` are mapped in `configs/benchmark.yaml` to the paper's beta grid.

A machine-readable summary is provided in `data/dataset_manifest.csv`.

Important: keep filenames unchanged when reproducing the paper results.
