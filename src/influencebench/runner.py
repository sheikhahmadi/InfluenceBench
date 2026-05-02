from __future__ import annotations

from pathlib import Path
import time
import pandas as pd

from influencebench.data import list_datasets, load_excel_dataset
from influencebench.metrics import evaluate_scores
from influencebench.registry import get_method
from influencebench.methods.learning import load_precomputed_scores


def _beta_aliases(beta_key, beta_column_map=None):
    aliases = [str(beta_key)]
    if beta_column_map:
        for raw, mapped in beta_column_map.items():
            try:
                mapped_str = f"{float(mapped):.2f}"
            except Exception:
                mapped_str = str(mapped)
            if str(beta_key) == mapped_str or str(beta_key) == str(mapped):
                aliases.append(str(raw))
    return list(dict.fromkeys(aliases))


def run_benchmark(dataset_dir, output_dir, methods, learning_score_dir=None, topk_fraction=0.05, beta_column_map=None):
    output_dir = Path(output_dir)
    (output_dir / "raw").mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics").mkdir(parents=True, exist_ok=True)

    rows = []
    datasets = list_datasets(dataset_dir)
    if not datasets:
        raise FileNotFoundError(f"No Excel datasets found in {dataset_dir}")

    for ds_path in datasets:
        bundle = load_excel_dataset(ds_path, beta_column_map=beta_column_map)
        for method_id in methods:
            spec = get_method(method_id)
            try:
                if spec.precomputed:
                    for beta_col, truth in bundle.sir_scores.items():
                        t0 = time.time()
                        aliases = _beta_aliases(beta_col, beta_column_map)
                        scores = load_precomputed_scores(method_id, bundle.name, learning_score_dir or output_dir / "raw" / "learning_scores", beta_aliases=aliases)
                        runtime = time.time() - t0
                        score_df = pd.DataFrame({"node": list(scores.keys()), "score": list(scores.values())})
                        safe_beta = str(beta_col).replace(".", "p").replace("/", "_")
                        score_df.to_csv(output_dir / "raw" / f"{bundle.name}__{method_id}__{safe_beta}.csv", index=False)
                        row = {"dataset": bundle.name, "method": method_id, "family": spec.family, "beta_col": beta_col, "runtime_sec": runtime}
                        row.update(evaluate_scores(scores, truth, topk_fraction))
                        rows.append(row)
                else:
                    t0 = time.time()
                    scores = spec.runner(bundle.graph)
                    runtime = time.time() - t0
                    score_df = pd.DataFrame({"node": list(scores.keys()), "score": list(scores.values())})
                    score_df.to_csv(output_dir / "raw" / f"{bundle.name}__{method_id}.csv", index=False)
                    for beta_col, truth in bundle.sir_scores.items():
                        row = {"dataset": bundle.name, "method": method_id, "family": spec.family, "beta_col": beta_col, "runtime_sec": runtime}
                        row.update(evaluate_scores(scores, truth, topk_fraction))
                        rows.append(row)
            except Exception as exc:
                rows.append({"dataset": bundle.name, "method": method_id, "family": spec.family, "beta_col": None, "runtime_sec": None, "error": str(exc)})

    metrics = pd.DataFrame(rows)
    metrics.to_csv(output_dir / "metrics" / "benchmark_metrics.csv", index=False)
    return metrics
