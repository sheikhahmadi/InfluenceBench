from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Hashable, List, Tuple
import re

import networkx as nx
import pandas as pd


@dataclass
class DatasetBundle:
    name: str
    path: Path
    graph: nx.Graph
    sir_scores: Dict[str, Dict[Hashable, float]]
    beta_order: List[str]


def canonical_dataset_name(path_or_name: str | Path) -> str:
    stem = Path(path_or_name).stem
    stem = re.sub(r"_withSIR$", "", stem, flags=re.IGNORECASE)
    stem = stem.replace(" ", "_")
    return stem


def canonical_node_id(x):
    """Canonicalize Excel node IDs so that 1, 1.0, and '1' align."""
    if pd.isna(x):
        return None
    if isinstance(x, float) and x.is_integer():
        return int(x)
    s = str(x).strip()
    if re.fullmatch(r"\d+\.0", s):
        return int(float(s))
    if re.fullmatch(r"\d+", s):
        return int(s)
    return s


def _find_edge_columns(df: pd.DataFrame) -> Tuple[str, str] | None:
    lower = {str(c).lower().strip(): c for c in df.columns}
    candidates = [
        ("source_column", "target_column"),
        ("source", "target"), ("src", "dst"), ("from", "to"),
        ("node1", "node2"), ("u", "v"), ("i", "j")
    ]
    for a, b in candidates:
        if a in lower and b in lower:
            return lower[a], lower[b]
    if df.shape[1] >= 2:
        return df.columns[0], df.columns[1]
    return None


def _find_node_column(df: pd.DataFrame):
    lower = {str(c).lower().strip(): c for c in df.columns}
    for key in ["node", "node_id", "id", "nodes"]:
        if key in lower:
            return lower[key]
    return df.columns[0]


def _find_beta_columns(df: pd.DataFrame) -> List[str]:
    beta_cols = []
    for c in df.columns:
        s = str(c).lower().strip()
        if re.fullmatch(r"beta_?\d+", s) or re.fullmatch(r"beta[_ -]?0?\.\d+", s):
            beta_cols.append(c)
        elif re.fullmatch(r"0\.\d+", s):
            beta_cols.append(c)
    return beta_cols


def _looks_like_edge_sheet(df: pd.DataFrame) -> bool:
    cols = _find_edge_columns(df)
    if cols is None:
        return False
    a, b = cols
    return df[[a, b]].dropna().shape[0] > 0


def _select_sheet(xls: pd.ExcelFile, preferred: str, predicate) -> str:
    lower_to_sheet = {s.lower(): s for s in xls.sheet_names}
    if preferred.lower() in lower_to_sheet:
        return lower_to_sheet[preferred.lower()]
    for sheet in xls.sheet_names:
        head = pd.read_excel(xls, sheet_name=sheet, nrows=10)
        if predicate(head):
            return sheet
    raise ValueError(f"Could not identify required sheet in {xls.io}")


def build_graph_from_edges(edge_df: pd.DataFrame) -> nx.Graph:
    cols = _find_edge_columns(edge_df)
    if cols is None:
        raise ValueError("Could not identify edge columns.")
    ucol, vcol = cols
    G = nx.Graph()
    for u_raw, v_raw in edge_df[[ucol, vcol]].dropna().itertuples(index=False, name=None):
        u, v = canonical_node_id(u_raw), canonical_node_id(v_raw)
        if u is not None and v is not None and u != v:
            G.add_edge(u, v)
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


def extract_sir_scores(sir_df: pd.DataFrame, beta_column_map: Dict[str, float] | None = None) -> tuple[Dict[str, Dict[Hashable, float]], List[str]]:
    beta_cols = _find_beta_columns(sir_df)
    if not beta_cols:
        raise ValueError("No SIR beta columns found.")
    node_col = _find_node_column(sir_df)
    sir_scores: Dict[str, Dict[Hashable, float]] = {}
    beta_order: List[str] = []
    for bc in beta_cols:
        raw_key = str(bc)
        if beta_column_map and raw_key in beta_column_map:
            key = f"{float(beta_column_map[raw_key]):.2f}"
        else:
            key = raw_key
        scores = {}
        for node_raw, val in sir_df[[node_col, bc]].dropna().itertuples(index=False, name=None):
            scores[canonical_node_id(node_raw)] = float(val)
        if scores:
            sir_scores[key] = scores
            beta_order.append(key)
    return sir_scores, beta_order


def load_excel_dataset(path: str | Path, beta_column_map: Dict[str, float] | None = None) -> DatasetBundle:
    path = Path(path)
    xls = pd.ExcelFile(path)
    edge_sheet = _select_sheet(xls, "Sheet1", _looks_like_edge_sheet)
    sir_sheet = _select_sheet(xls, "SIR", lambda df: len(_find_beta_columns(df)) > 0)

    edge_df = pd.read_excel(xls, sheet_name=edge_sheet)
    sir_df = pd.read_excel(xls, sheet_name=sir_sheet)

    G = build_graph_from_edges(edge_df)
    sir_scores, beta_order = extract_sir_scores(sir_df, beta_column_map=beta_column_map)

    # Ensure all labelled nodes exist in the graph, preserving isolated nodes if any.
    for scores in sir_scores.values():
        G.add_nodes_from(scores.keys())

    return DatasetBundle(
        name=canonical_dataset_name(path),
        path=path,
        graph=G,
        sir_scores=sir_scores,
        beta_order=beta_order,
    )


def list_datasets(dataset_dir: str | Path) -> List[Path]:
    dataset_dir = Path(dataset_dir)
    return sorted(dataset_dir.glob("*.xlsx")) + sorted(dataset_dir.glob("*.xls"))
