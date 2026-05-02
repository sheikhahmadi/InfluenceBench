import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import pandas as pd
from influencebench.aggregation import aggregate_metrics


def resolve_path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


parser = argparse.ArgumentParser()
parser.add_argument("--metrics", default="results/metrics/benchmark_metrics.csv")
parser.add_argument("--out", default="results/tables/method_ranking.csv")
args = parser.parse_args()

metrics_path = resolve_path(args.metrics)
out_path = resolve_path(args.out)

df = pd.read_csv(metrics_path)
agg = aggregate_metrics(df)
out_path.parent.mkdir(parents=True, exist_ok=True)
agg.to_csv(out_path, index=False)
print(agg)
print(f"Saved: {out_path}")
