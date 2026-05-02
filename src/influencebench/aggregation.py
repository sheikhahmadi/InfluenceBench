from __future__ import annotations
import pandas as pd


def standardize_metrics_schema(metrics: pd.DataFrame) -> pd.DataFrame:
    df = metrics.copy()
    rename = {"tau": "kendall_tau", "spearman": "spearman_rho", "jaccard_5pct": "topk_overlap", "beta": "beta_col"}
    return df.rename(columns={k: v for k, v in rename.items() if k in df.columns and v not in df.columns})


def aggregate_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    df = standardize_metrics_schema(metrics)
    ok = df[df["error"].isna()] if "error" in df.columns else df
    aggregations = {
        "mean_tau": ("kendall_tau", "mean"),
        "std_tau": ("kendall_tau", "std"),
        "mean_spearman": ("spearman_rho", "mean"),
        "mean_topk_overlap": ("topk_overlap", "mean"),
        "mean_monotonicity": ("monotonicity", "mean"),
        "n_evaluations": ("kendall_tau", "count"),
    }
    if "runtime_sec" in ok.columns:
        aggregations["mean_runtime_sec"] = ("runtime_sec", "mean")
    return ok.groupby(["method", "family"], as_index=False).agg(**aggregations).sort_values(["mean_tau", "mean_topk_overlap"], ascending=False)
