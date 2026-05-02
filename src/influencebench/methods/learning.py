from __future__ import annotations

from pathlib import Path
import pandas as pd
from influencebench.data import canonical_node_id, canonical_dataset_name


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported score file format: {path}")


def _candidate_paths(base: Path, dataset_name: str) -> list[Path]:
    canonical = canonical_dataset_name(dataset_name)
    candidates = []
    for name in [dataset_name, canonical, f"{canonical}_withSIR", dataset_name.replace("_", " ")]:
        for ext in [".csv", ".xlsx", ".xls"]:
            candidates.append(base / f"{name}{ext}")
    candidates.extend([base / "all_node_scores.csv", base / "node_scores.csv"])
    seen = set()
    unique = []
    for p in candidates:
        if p not in seen:
            unique.append(p)
            seen.add(p)
    return unique


def _select_score_column(df: pd.DataFrame, method_id: str, node_col: str) -> str:
    lower = {str(c).lower().strip(): c for c in df.columns}
    for key in ["score", f"{method_id.lower()}_score", method_id.lower(), "pred_score", "prediction", "influence_score", "rank_score"]:
        if key in lower:
            return lower[key]
    numeric = [c for c in df.columns if c != node_col and pd.api.types.is_numeric_dtype(df[c])]
    if not numeric:
        raise ValueError("No numeric score column found in precomputed score file.")
    return numeric[0]


def load_precomputed_scores(method_id: str, dataset_name: str, score_dir: str | Path, beta_aliases: list[str] | None = None) -> dict:
    """Load node-level scores for a learning-based method.

    Canonical layout:
        results/raw/learning_scores/<method>/<dataset>.csv

    If a beta-specific file contains `beta_col`, rows are filtered using aliases such as ["0.01", "Beta_0"].
    """
    base = Path(score_dir) / method_id
    path = next((p for p in _candidate_paths(base, dataset_name) if p.exists()), None)
    if path is None:
        raise FileNotFoundError(f"Missing precomputed scores for {method_id}/{dataset_name} under {base}")

    df = _read_table(path)
    lower = {str(c).lower().strip(): c for c in df.columns}
    canonical = canonical_dataset_name(dataset_name)
    if "dataset_canonical" in lower:
        ds_col = lower["dataset_canonical"]
        df = df[df[ds_col].astype(str).map(canonical_dataset_name) == canonical]
    elif "dataset" in lower:
        ds_col = lower["dataset"]
        df = df[df[ds_col].astype(str).map(canonical_dataset_name) == canonical]

    lower = {str(c).lower().strip(): c for c in df.columns}
    if beta_aliases and "beta_col" in lower:
        beta_col = lower["beta_col"]
        aliases = {str(x) for x in beta_aliases}
        df = df[df[beta_col].astype(str).isin(aliases)]

    lower = {str(c).lower().strip(): c for c in df.columns}
    node_col = next((lower[k] for k in ["node", "node_id", "id", "nodes"] if k in lower), df.columns[0])
    score_col = _select_score_column(df, method_id, node_col)
    out = {}
    for _, r in df[[node_col, score_col]].dropna().iterrows():
        out[canonical_node_id(r[node_col])] = float(r[score_col])
    if not out:
        raise ValueError(f"No usable scores after filtering {path} for dataset={dataset_name}, beta_aliases={beta_aliases}")
    return out
