import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml
from influencebench.runner import run_benchmark


def resolve_path(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/benchmark.yaml")
args = parser.parse_args()

config_path = resolve_path(args.config)
with open(config_path, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

paths = cfg["paths"]
metrics = run_benchmark(
    dataset_dir=resolve_path(paths["dataset_dir"]),
    output_dir=resolve_path(paths["output_dir"]),
    methods=cfg["methods"],
    learning_score_dir=resolve_path(paths.get("learning_score_dir", "results/raw/learning_scores")),
    topk_fraction=cfg["evaluation"].get("topk_fraction", 0.05),
    beta_column_map=cfg.get("sir", {}).get("beta_column_map"),
)
print(metrics.tail())
print(f"Saved: {resolve_path(paths['output_dir']) / 'metrics' / 'benchmark_metrics.csv'}")
