# Results and learning-score integration

The repository separates reproducibility into three layers.

## 1. Final manuscript results

```text
results/final/all_final_metrics.csv
results/final/benchmark_final_complete.xlsx
```

These files are the canonical tables for reproducing the reported aggregate benchmark rankings.

## 2. Learning-based method artifacts

Full framework outputs are stored under:

```text
results/learning_artifacts/{agnn,cnini,eml,mrcnn}/
```

Filename suffixes from local exports, such as `(1)` or `(2)`, have been removed.

## 3. Canonical node-level score files

The benchmark runner reads learning-based precomputed scores from:

```text
results/raw/learning_scores/<method>/<dataset>.csv
```

AGNN, M-RCNN, and CNINI have one score per node per dataset. EML has beta-specific scores and is filtered by `beta_col` during evaluation.

To regenerate an overall ranking from the supplied final metrics, run:

```bash
PYTHONPATH=src python scripts/aggregate_results.py \
  --metrics results/final/all_final_metrics.csv \
  --out results/final/method_ranking_from_final_metrics.csv
```
