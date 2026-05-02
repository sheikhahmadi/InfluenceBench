from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from influencebench.registry import REGISTRY

required = [
    "configs/benchmark.yaml",
    "src/influencebench/data.py",
    "src/influencebench/metrics.py",
    "src/influencebench/registry.py",
    "scripts/run_benchmark.py",
]

missing = [p for p in required if not (PROJECT_ROOT / p).exists()]
if missing:
    raise SystemExit(f"Missing required files: {missing}")

dataset_count = len(list((PROJECT_ROOT / "data/raw").glob("*.xlsx")))
print(f"Repository structure OK.")
print(f"Datasets found: {dataset_count}")
print(f"Registered methods: {len(REGISTRY)}")
print(", ".join(REGISTRY))
