# Dataset schema

The benchmark uses 17 real-world network datasets stored as Excel workbooks. The loader is intentionally strict enough for reproducibility and flexible enough to tolerate common Excel variants.

## Workbook layout

Each dataset file is expected to contain:

| Sheet | Required columns | Purpose |
|---|---|---|
| `Sheet1` | `source_column`, `target_column` | Edge list used to construct an undirected NetworkX graph. |
| `SIR` | `Node`, `Beta_0`, ..., `Beta_9` | Node-level SIR spreading-power labels. |

The beta mapping is defined centrally in `configs/benchmark.yaml`.

## Canonical names

Dataset filenames ending in `_withSIR.xlsx` are converted to canonical dataset names by removing `_withSIR` and replacing spaces with underscores. For example:

`Adolescent health_withSIR.xlsx` -> `Adolescent_health`

This naming is used in result files, tables, and precomputed learning-method score files.

## Learning-method scores

For learning-based methods, place precomputed node scores here:

```text
results/raw/learning_scores/<method>/<dataset>.csv
```

For example:

```text
results/raw/learning_scores/agnn/Email.csv
```

Each score file should contain a node column named `node`, `node_id`, `id`, or `nodes`, and a score column named `score`, `pred_score`, `influence_score`, or the method ID.
