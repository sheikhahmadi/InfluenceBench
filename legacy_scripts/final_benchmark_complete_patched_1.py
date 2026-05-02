# Jupyter-only: !pip install openpyxl


import os
import gc
import json
import time
import math
import warnings
from pathlib import Path
from collections import defaultdict
from typing import Dict, Hashable, Optional, Tuple

import numpy as np
import pandas as pd
import networkx as nx

from scipy import sparse
from scipy.stats import kendalltau, spearmanr

warnings.filterwarnings("ignore")

# -----------------------------
# Global paths
# -----------------------------
DEFAULT_DATASET_DIR = Path("/home/ec2-user/SageMaker/BenchmarkPaper/datasets")
DEFAULT_OUTPUT_DIR  = Path("/home/ec2-user/SageMaker/BenchmarkPaper/results/unified_benchmark_final")

DATASET_DIR = Path(os.environ.get("BENCHMARK_DATASET_DIR", str(DEFAULT_DATASET_DIR)))

try:
    OUTPUT_DIR = Path(os.environ.get("BENCHMARK_OUTPUT_DIR", str(DEFAULT_OUTPUT_DIR)))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
except Exception:
    OUTPUT_DIR = Path("/mnt/data/unified_benchmark_final")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SCORES_DIR  = OUTPUT_DIR / "scores"
METRICS_DIR = OUTPUT_DIR / "metrics"
FIG_DIR     = OUTPUT_DIR / "figures"

for d in [SCORES_DIR, METRICS_DIR, FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

TOPK_FRACS = [0.01, 0.05, 0.10]
DEFAULT_SEED = 42


# Structural methods already executable in this notebook
STRUCTURAL_METHOD_IDS = [
    "dc", "h", "nd", "slc", "laspn",
    "bc", "cc", "pr",
    "ks",
    "glc",
    "cagm",
    "dkbc",
    "mv",
    "mdc",
]

# Methods present as architecture-ready scaffold / adapters
SCAFFOLD_METHOD_IDS = [
    "csrm",
    "eml",
    "agnn",
    "mrcnn",
    "cnini",
]

METHOD_IDS = STRUCTURAL_METHOD_IDS + SCAFFOLD_METHOD_IDS

print("DATASET_DIR =", DATASET_DIR)
print("OUTPUT_DIR  =", OUTPUT_DIR)
print("Executable structural methods:", STRUCTURAL_METHOD_IDS)
print("Scaffold / asset-aware methods:", SCAFFOLD_METHOD_IDS)
print("All registered method IDs:", METHOD_IDS)



def safe_float(x, default=0.0):
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


def canonical_node_list(G):
    return sorted([str(n) for n in G.nodes()], key=lambda x: (len(x), x))


def align_score_dict(score_dict, node_list):
    aligned = {}
    for n in node_list:
        aligned[str(n)] = safe_float(score_dict.get(str(n), score_dict.get(n, 0.0)))
    return aligned


def scores_to_rank_df(score_dict, node_list):
    aligned = align_score_dict(score_dict, node_list)
    df = pd.DataFrame({
        "node_id": node_list,
        "score": [aligned[n] for n in node_list]
    })
    df["rank"] = df["score"].rank(method="first", ascending=False).astype(int)
    df = df.sort_values(["rank", "node_id"]).reset_index(drop=True)
    return df


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def infer_edge_columns(df):
    cols = [str(c).strip().lower() for c in df.columns]
    original = list(df.columns)

    candidates_src = ["source", "src", "from", "node1", "u", "source_column"]
    candidates_dst = ["target", "dst", "to", "node2", "v", "target_column"]

    src_col = None
    dst_col = None

    for c0, c in zip(original, cols):
        if c in candidates_src and src_col is None:
            src_col = c0
        if c in candidates_dst and dst_col is None:
            dst_col = c0

    if src_col is None or dst_col is None:
        if len(df.columns) >= 2:
            src_col, dst_col = df.columns[:2]
        else:
            raise ValueError("Could not infer source/target columns.")

    return src_col, dst_col


def ensure_simple_undirected_graph(G: nx.Graph) -> nx.Graph:
    if isinstance(G, (nx.DiGraph, nx.MultiDiGraph)):
        H = nx.Graph()
        H.add_nodes_from(G.nodes())
        H.add_edges_from(G.to_undirected().edges())
    elif isinstance(G, nx.MultiGraph):
        H = nx.Graph()
        H.add_nodes_from(G.nodes())
        H.add_edges_from(G.edges())
    else:
        H = G.copy()

    H.remove_edges_from(nx.selfloop_edges(H))
    return H


def detect_sir_sheet(xls):
    for s in xls.sheet_names:
        name = str(s).lower()
        if "sir" in name:
            return s
    return None


def choose_edge_sheet(xls):
    best_sheet = None
    best_score = -1
    for s in xls.sheet_names:
        if "sir" in str(s).lower():
            continue
        try:
            tmp = pd.read_excel(xls, sheet_name=s)
            score = len(tmp.columns) + len(tmp)
            if score > best_score:
                best_sheet = s
                best_score = score
        except Exception:
            pass
    if best_sheet is None:
        best_sheet = xls.sheet_names[0]
    return best_sheet


def load_excel_dataset(path):
    path = Path(path)
    xls = pd.ExcelFile(path)

    edge_sheet = choose_edge_sheet(xls)
    edges_raw = pd.read_excel(xls, sheet_name=edge_sheet)

    src_col, dst_col = infer_edge_columns(edges_raw)

    edges = edges_raw[[src_col, dst_col]].copy()
    edges.columns = ["src", "dst"]
    edges["src"] = edges["src"].astype(str).str.strip()
    edges["dst"] = edges["dst"].astype(str).str.strip()
    edges = edges[(edges["src"] != "") & (edges["dst"] != "")]
    edges = edges[edges["src"] != edges["dst"]]
    edges = edges.drop_duplicates()

    G = nx.from_pandas_edgelist(edges, source="src", target="dst")
    G = ensure_simple_undirected_graph(G)

    if G.number_of_nodes() == 0:
        raise ValueError(f"Empty graph after cleaning: {path.name}")

    if not nx.is_connected(G):
        gcc_nodes = max(nx.connected_components(G), key=len)
        G = G.subgraph(gcc_nodes).copy()

    node_list = canonical_node_list(G)

    sir_sheet = detect_sir_sheet(xls)
    sir_df = None
    beta_cols = []

    if sir_sheet is not None:
        sir_df = pd.read_excel(xls, sheet_name=sir_sheet)
        sir_df.columns = [str(c).strip() for c in sir_df.columns]

        possible_node_cols = ["node", "node_id", "id", "Node", "Node_ID"]
        node_col = None
        for c in sir_df.columns:
            if c in possible_node_cols:
                node_col = c
                break
        if node_col is None:
            node_col = sir_df.columns[0]

        sir_df[node_col] = sir_df[node_col].astype(str).str.strip()
        beta_cols = [c for c in sir_df.columns if str(c).lower().startswith("beta")]
        sir_df = sir_df[[node_col] + beta_cols].copy()
        sir_df = sir_df.rename(columns={node_col: "node_id"})
        sir_df = sir_df[sir_df["node_id"].isin(node_list)].copy()
        sir_df = sir_df.drop_duplicates(subset=["node_id"]).reset_index(drop=True)

    bundle = {
        "dataset_name": path.stem,
        "dataset_path": str(path),
        "graph_nx": G,
        "node_list": node_list,
        "node_to_idx": {n: i for i, n in enumerate(node_list)},
        "sir_df": sir_df,
        "beta_cols": beta_cols,
        "cache": {},
        "meta": {
            "n_nodes": G.number_of_nodes(),
            "n_edges": G.number_of_edges(),
            "edge_sheet": edge_sheet,
            "sir_sheet": sir_sheet,
            "src_col": src_col,
            "dst_col": dst_col,
        }
    }
    return bundle


def discover_excel_datasets(dataset_dir):
    dataset_dir = Path(dataset_dir)
    return sorted(dataset_dir.glob("*.xlsx"))


files = discover_excel_datasets(DATASET_DIR)
print(f"Found {len(files)} Excel dataset files.")
for f in files[:10]:
    print(" -", f.name)


def get_degree_dict(bundle):
    cache = bundle["cache"]
    if "degree_dict" not in cache:
        G = bundle["graph_nx"]
        cache["degree_dict"] = {str(n): int(d) for n, d in G.degree()}
    return cache["degree_dict"]


def get_core_numbers(bundle):
    cache = bundle["cache"]
    if "core_numbers" not in cache:
        G = bundle["graph_nx"]
        cache["core_numbers"] = {str(n): int(v) for n, v in nx.core_number(G).items()}
    return cache["core_numbers"]


def get_pagerank(bundle, alpha=0.85):
    cache = bundle["cache"]
    key = f"pagerank_alpha_{alpha}"
    if key not in cache:
        G = bundle["graph_nx"]
        cache[key] = {str(n): float(v) for n, v in nx.pagerank(G, alpha=alpha).items()}
    return cache[key]


def build_sir_nested_dict(bundle):
    sir_df = bundle["sir_df"]
    beta_cols = bundle["beta_cols"]

    if sir_df is None or len(beta_cols) == 0:
        return None

    out = {}
    for _, row in sir_df.iterrows():
        nid = str(row["node_id"])
        out[nid] = {b: safe_float(row[b]) for b in beta_cols}
    return out


def finalize_result(method, family, score_dict, node_list, t0=None, params=None,
                    protocol="classical", fit_time_sec=0.0, deterministic=True,
                    infer_time_override=None):
    aligned = align_score_dict(score_dict, node_list)
    if infer_time_override is None:
        infer_time = (time.time() - t0) if t0 is not None else 0.0
    else:
        infer_time = float(infer_time_override)
    return {
        "method": method,
        "family": family,
        "scores": aligned,
        "meta": {
            "protocol": protocol,
            "deterministic": deterministic,
            "fit_time_sec": float(fit_time_sec),
            "infer_time_sec": float(infer_time),
            "total_time_sec": float(fit_time_sec + infer_time),
            "params": params or {}
        }
    }


def get_sir_score_dict(bundle, beta_col):
    sir_df = bundle["sir_df"]
    if sir_df is None or beta_col not in sir_df.columns:
        return None
    return {str(r["node_id"]): safe_float(r[beta_col]) for _, r in sir_df.iterrows()}


def monotonicity_from_scores(score_dict):
    vals = list(score_dict.values())
    n = len(vals)
    if n <= 1:
        return 1.0
    counts = pd.Series(vals).value_counts()
    ties = sum(c * (c - 1) for c in counts)
    return 1.0 - ties / (n * (n - 1))


def kendall_tau_dict(pred_scores, true_scores, node_list):
    x = [safe_float(pred_scores.get(n, 0.0)) for n in node_list]
    y = [safe_float(true_scores.get(n, 0.0)) for n in node_list]
    return safe_float(kendalltau(x, y).correlation, default=np.nan)


def spearman_dict(pred_scores, true_scores, node_list):
    x = [safe_float(pred_scores.get(n, 0.0)) for n in node_list]
    y = [safe_float(true_scores.get(n, 0.0)) for n in node_list]
    return safe_float(spearmanr(x, y).correlation, default=np.nan)


def topk_nodes(score_dict, node_list, frac):
    n = len(node_list)
    k = max(1, int(round(n * frac)))
    df = scores_to_rank_df(score_dict, node_list)
    return list(df.head(k)["node_id"])


def jaccard_at_k(pred_scores, true_scores, node_list, frac):
    a = set(topk_nodes(pred_scores, node_list, frac))
    b = set(topk_nodes(true_scores, node_list, frac))
    denom = len(a | b)
    return 1.0 if denom == 0 else len(a & b) / denom


def evaluate_method_on_bundle(result, bundle):
    node_list = bundle["node_list"]
    beta_cols = bundle["beta_cols"]

    rows = []
    pred_scores = result["scores"]

    if bundle["sir_df"] is None or len(beta_cols) == 0:
        rows.append({
            "dataset": bundle["dataset_name"],
            "method": result["method"],
            "family": result["family"],
            "protocol": result["meta"]["protocol"],
            "beta": None,
            "tau": np.nan,
            "spearman": np.nan,
            "jaccard_1": np.nan,
            "jaccard_5": np.nan,
            "jaccard_10": np.nan,
            "monotonicity": monotonicity_from_scores(pred_scores),
            "fit_time_sec": result["meta"]["fit_time_sec"],
            "infer_time_sec": result["meta"]["infer_time_sec"],
            "total_time_sec": result["meta"]["total_time_sec"],
        })
        return pd.DataFrame(rows)

    for beta in beta_cols:
        true_scores = get_sir_score_dict(bundle, beta)
        rows.append({
            "dataset": bundle["dataset_name"],
            "method": result["method"],
            "family": result["family"],
            "protocol": result["meta"]["protocol"],
            "beta": beta,
            "tau": kendall_tau_dict(pred_scores, true_scores, node_list),
            "spearman": spearman_dict(pred_scores, true_scores, node_list),
            "jaccard_1": jaccard_at_k(pred_scores, true_scores, node_list, 0.01),
            "jaccard_5": jaccard_at_k(pred_scores, true_scores, node_list, 0.05),
            "jaccard_10": jaccard_at_k(pred_scores, true_scores, node_list, 0.10),
            "monotonicity": monotonicity_from_scores(pred_scores),
            "fit_time_sec": result["meta"]["fit_time_sec"],
            "infer_time_sec": result["meta"]["infer_time_sec"],
            "total_time_sec": result["meta"]["total_time_sec"],
        })
    return pd.DataFrame(rows)


def h_index_from_values(values):
    vals = sorted([int(v) for v in values], reverse=True)
    h = 0
    for i, v in enumerate(vals, start=1):
        if v >= i:
            h = i
        else:
            break
    return h


def run_dc(bundle, *, params=None, seed=42):
    t0 = time.time()
    G = bundle["graph_nx"]
    score_dict = {str(n): float(d) for n, d in G.degree()}
    return finalize_result("dc", "neighborhood", score_dict, bundle["node_list"], t0, params=params)


def run_h(bundle, *, params=None, seed=42):
    t0 = time.time()
    G = bundle["graph_nx"]
    deg = get_degree_dict(bundle)
    score_dict = {}
    for n in G.nodes():
        nbr_deg = [deg[str(nb)] for nb in G.neighbors(n)]
        score_dict[str(n)] = float(h_index_from_values(nbr_deg))
    return finalize_result("h", "neighborhood", score_dict, bundle["node_list"], t0, params=params)


def run_nd(bundle, *, params=None, seed=42):
    t0 = time.time()
    G = bundle["graph_nx"]
    deg = get_degree_dict(bundle)
    score_dict = {}
    for n in G.nodes():
        score_dict[str(n)] = float(sum(deg[str(nb)] for nb in G.neighbors(n)))
    return finalize_result("nd", "neighborhood", score_dict, bundle["node_list"], t0, params=params)


def run_slc(bundle, *, params=None, seed=42):
    t0 = time.time()
    G = bundle["graph_nx"]
    deg = get_degree_dict(bundle)

    q = {}
    for n in G.nodes():
        q[str(n)] = sum(deg[str(nb)] for nb in G.neighbors(n))

    score_dict = {}
    for n in G.nodes():
        score_dict[str(n)] = float(sum(q[str(nb)] for nb in G.neighbors(n)))

    return finalize_result("slc", "neighborhood", score_dict, bundle["node_list"], t0, params=params)


def run_bc(bundle, *, params=None, seed=42):
    t0 = time.time()
    G = bundle["graph_nx"]
    approx_k = None if params is None else params.get("k", None)
    if approx_k is None:
        score_dict = {str(n): float(v) for n, v in nx.betweenness_centrality(G, normalized=True).items()}
    else:
        score_dict = {str(n): float(v) for n, v in nx.betweenness_centrality(G, k=approx_k, normalized=True, seed=seed).items()}
    return finalize_result("bc", "global", score_dict, bundle["node_list"], t0, params=params, deterministic=(approx_k is None))


def run_cc(bundle, *, params=None, seed=42):
    t0 = time.time()
    G = bundle["graph_nx"]
    score_dict = {str(n): float(v) for n, v in nx.closeness_centrality(G).items()}
    return finalize_result("cc", "global", score_dict, bundle["node_list"], t0, params=params)


def run_pr(bundle, *, params=None, seed=42):
    t0 = time.time()
    alpha = 0.85 if params is None else params.get("alpha", 0.85)
    score_dict = get_pagerank(bundle, alpha=alpha)
    return finalize_result("pr", "global", score_dict, bundle["node_list"], t0, params={"alpha": alpha})


def run_ks(bundle, *, params=None, seed=42):
    t0 = time.time()
    score_dict = {str(k): float(v) for k, v in get_core_numbers(bundle).items()}
    return finalize_result("ks", "core", score_dict, bundle["node_list"], t0, params=params)


def compute_glc(G, lam=0.5):
    pc = {}
    for i in G.nodes():
        nbrs = set(G.neighbors(i))
        ego = nbrs | {i}
        s = sum(len(set(G.neighbors(j)) & ego) for j in nbrs)
        pc[i] = G.degree(i) * s

    n = G.number_of_nodes()
    target = int(n * lam)
    assigned, clusters = set(), []

    while len(assigned) < target:
        rem = {v: pc[v] for v in G.nodes() if v not in assigned}
        if not rem:
            break
        pm = max(rem.values())
        if pm == 0:
            break

        init = max([v for v, p in rem.items() if p == pm], key=lambda v: G.degree(v))
        cl = {init}

        for j in G.neighbors(init):
            if j not in assigned and pc.get(j, 0) >= pm / 2:
                cl.add(j)

        for _ in range(3):
            bd = set()
            for v in cl:
                for u in G.neighbors(v):
                    if u not in cl and u not in assigned:
                        bd.add(u)

            for d in sorted(bd, key=lambda v: G.degree(v)):
                ki = sum(1 for u in G.neighbors(d) if u in cl)
                if ki >= G.degree(d) - ki:
                    cl.add(d)

        for v in cl:
            pc[v] = 0

        assigned |= cl
        clusters.append(cl)

    gc_nodes = set(max(cl, key=lambda v: G.degree(v)) for cl in clusters if len(cl) > 0)
    ks = nx.core_number(G)
    LI = {i: sum(ks[j] for j in G.neighbors(i)) for i in G.nodes()}
    dist = {u: nx.single_source_shortest_path_length(G, u) for u in gc_nodes}

    scores = {}
    for i in G.nodes():
        val = 0.0
        for u in gc_nodes:
            d = dist[u].get(i, None)
            if d is not None:
                val += LI[u] / (2 ** d)
        scores[str(i)] = float(LI[i] * val)
    return scores


def run_glc(bundle, *, params=None, seed=42):
    t0 = time.time()
    G = bundle["graph_nx"]
    lam = 0.5 if params is None else params.get("lam", 0.5)
    score_dict = compute_glc(G, lam=lam)
    return finalize_result("glc", "hybrid", score_dict, bundle["node_list"], t0, params={"lam": lam})


def compute_iteration_kshell(G):
    H = G.copy()
    iks = {}
    current_shell = 1
    while H.number_of_nodes() > 0:
        iteration = 0
        removed_in_shell = True
        max_iter = 0
        shell_nodes = []
        while removed_in_shell:
            removed_in_shell = False
            to_remove = [v for v in H.nodes() if H.degree(v) <= current_shell]
            if to_remove:
                removed_in_shell = True
                iteration += 1
                max_iter = iteration
                for v in to_remove:
                    shell_nodes.append((v, current_shell, iteration))
                H.remove_nodes_from(to_remove)
        if not shell_nodes and H.number_of_nodes() > 0:
            current_shell += 1
            continue
        for v, ks_val, iter_val in shell_nodes:
            if max_iter > 1:
                iks[v] = ks_val + (iter_val - 1) / max_iter
            else:
                iks[v] = float(ks_val)
        current_shell += 1
    return iks


def compute_cagm(G, sir_dict=None, beta_cols=None):
    t_start = time.time()
    nodes = sorted(G.nodes(), key=lambda x: str(x))
    n = len(nodes)
    n2i = {v: i for i, v in enumerate(nodes)}

    deg_dict = dict(G.degree())
    deg = np.array([deg_dict[v] for v in nodes], dtype=float)

    dist_matrix = np.full((n, n), 32767, dtype=np.int16)
    for idx_v, v in enumerate(nodes):
        sp = nx.single_source_shortest_path_length(G, v)
        for u, d in sp.items():
            dist_matrix[idx_v, n2i[u]] = d
    np.fill_diagonal(dist_matrix, 0)

    iks_dict = compute_iteration_kshell(G)
    iks = np.array([iks_dict.get(v, 1.0) for v in nodes])
    iks_max = np.max(iks)
    iks_min = np.min(iks)
    iks_range = max(iks_max - iks_min, 1e-10)

    r_list, c_list = [], []
    for u, v in G.edges():
        r_list.extend([n2i[u], n2i[v]])
        c_list.extend([n2i[v], n2i[u]])
    A_sp = sparse.csr_matrix((np.ones(len(r_list)), (r_list, c_list)), shape=(n, n))

    if n <= 2000:
        A_dense = A_sp.toarray()
        eigenvalues, Q = np.linalg.eigh(A_dense)
        exp_lambdas = np.exp(eigenvalues)
        X = (Q * exp_lambdas[None, :]) @ Q.T
    else:
        from scipy.sparse.linalg import eigsh
        k_eig = min(300, n - 2)
        eigenvalues, Q = eigsh(A_sp.astype(float), k=k_eig, which='LM')
        exp_lambdas = np.exp(eigenvalues)
        X = (Q * exp_lambdas[None, :]) @ Q.T

    X_min, X_max = np.min(X), np.max(X)
    P = (X - X_min) / (X_max - X_min) if X_max > X_min else np.zeros_like(X)
    del X

    dtype = np.float32 if n > 3000 else np.float64
    P = P.astype(dtype)
    dist_f = dist_matrix.astype(dtype)
    dist_f[dist_matrix == 32767] = np.finfo(dtype).max
    d2 = dist_f ** 2
    d2[d2 == 0] = np.finfo(dtype).max
    iks_diff = (iks[:, None] - iks[None, :]).astype(dtype)
    g_matrix = np.exp(iks_diff / dtype(iks_range))
    np.fill_diagonal(g_matrix, 0)
    deg_f = deg.astype(dtype)
    deg_prod = deg_f[:, None] * deg_f[None, :]
    PF = P * g_matrix * deg_prod / d2
    PF[dist_matrix == 32767] = 0
    np.fill_diagonal(PF, 0)
    del g_matrix, deg_prod, d2, iks_diff, P, dist_f

    def _score_delta(delta):
        iks_s_target = iks + 2 * iks_range * np.log(delta)
        R = np.ones(n)
        for i in range(n):
            diffs = np.abs(iks - iks_s_target[i])
            diffs[i] = np.inf
            min_diff = np.min(diffs)
            mask = diffs <= min_diff + 0.5
            if not np.any(mask):
                mask = np.ones(n, dtype=bool)
                mask[i] = False
            k_s = np.mean(deg[mask])
            d_vals = dist_matrix[i, mask]
            d_vals = d_vals[d_vals < 32767]
            d_is = np.mean(d_vals.astype(float)) if len(d_vals) > 0 else 1.0
            if d_is <= 0 or deg[i] <= 0:
                R[i] = 1.0
            else:
                R[i] = max(d_is / (1 + delta * np.sqrt(k_s / deg[i])), 0.5)
        scores = np.zeros(n)
        for i in range(n):
            floor_R = int(np.floor(R[i]))
            frac = R[i] - floor_R
            ceil_R = floor_R + 1
            mask_int = (dist_matrix[i] <= floor_R) & (dist_matrix[i] > 0)
            score = np.sum(PF[i, mask_int])
            if frac > 0.001:
                mask_frac = (dist_matrix[i] == ceil_R)
                score += frac * np.sum(PF[i, mask_frac])
            scores[i] = score
        return scores

    sir_mid = beta_cols[len(beta_cols) // 2] if beta_cols else None
    sir_vals = np.array([sir_dict[v][sir_mid] for v in nodes]) if sir_dict else None

    scores_fixed = _score_delta(0.9)

    delta_values = np.arange(0.6, 1.75, 0.1)
    best_tau = -1
    best_delta = 0.9
    best_scores = scores_fixed.copy()
    if sir_vals is not None:
        for delta in delta_values:
            sc = _score_delta(delta)
            tau, _ = kendalltau(sir_vals, sc)
            if tau > best_tau:
                best_tau = tau
                best_delta = delta
                best_scores = sc.copy()

    total_time = (time.time() - t_start) * 1000
    return {
        'scores_oracle': best_scores,
        'scores_fixed': scores_fixed,
        'delta_oracle': best_delta,
        'time_ms': total_time,
    }


def run_cagm_fixed(bundle, *, params=None, seed=42):
    G = bundle["graph_nx"]
    node_list = bundle["node_list"]
    beta_cols = bundle["beta_cols"]
    sir_dict = build_sir_nested_dict(bundle) if bundle["sir_df"] is not None else None

    out = compute_cagm(G, sir_dict=sir_dict, beta_cols=beta_cols)
    nodes_sorted = sorted(G.nodes(), key=lambda x: str(x))
    score_dict = {str(n): float(s) for n, s in zip(nodes_sorted, out["scores_fixed"])}

    result = {
        "method": "cagm_fixed",
        "family": "gravity",
        "scores": align_score_dict(score_dict, node_list),
        "meta": {
            "protocol": "classical",
            "deterministic": True,
            "fit_time_sec": 0.0,
            "infer_time_sec": float(out["time_ms"]) / 1000.0,
            "total_time_sec": float(out["time_ms"]) / 1000.0,
            "params": {"delta": 0.9, "mode": "fixed"}
        }
    }
    return result


def _largest_connected_component_graph(G: nx.Graph) -> nx.Graph:
    if G.number_of_nodes() == 0:
        return G.copy()
    if nx.is_connected(G):
        return G.copy()
    largest_cc = max(nx.connected_components(G), key=len)
    return G.subgraph(largest_cc).copy()


def mean_shortest_path_connected(G: nx.Graph) -> float:
    H = _largest_connected_component_graph(ensure_simple_undirected_graph(G))
    if H.number_of_nodes() <= 1:
        return 0.0
    return float(nx.average_shortest_path_length(H))


def choose_dkbc_radius(G: nx.Graph, mode: str = "paper_default") -> int:
    mode = mode.lower()
    if mode == "paper_default":
        return 2
    if mode == "adaptive_half_avg_dist":
        avg_d = mean_shortest_path_connected(G)
        return max(1, int(round(0.5 * avg_d)))
    raise ValueError(f"Unknown radius mode: {mode}")


def compute_dkbc(
    G: nx.Graph,
    epsilon: float = 0.5,
    R: Optional[int] = None,
    radius_mode: str = "paper_default",
    betweenness_normalized: bool = True,
    return_details: bool = False,
):
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be in [0, 1].")

    H = ensure_simple_undirected_graph(G)
    if H.number_of_nodes() == 0:
        return ({}, {}) if return_details else {}

    if R is None:
        R = choose_dkbc_radius(H, mode=radius_mode)

    dc = nx.degree_centrality(H)
    ks = nx.core_number(H)
    bc = nx.betweenness_centrality(H, normalized=betweenness_normalized)

    nodes = list(H.nodes())

    dc_vals = list(dc.values())
    ks_vals = list(ks.values())
    bc_vals = list(bc.values())

    dc_max = max(dc_vals) if dc_vals else 1.0
    ks_max = max(ks_vals) if ks_vals else 1.0
    bc_max = max(bc_vals) if bc_vals else 1.0

    dc_mid = float(pd.Series(dc_vals).median()) if dc_vals else 0.0
    ks_mid = float(pd.Series(ks_vals).median()) if ks_vals else 0.0
    bc_mid = float(pd.Series(bc_vals).median()) if bc_vals else 0.0

    ks_min = min(ks_vals) if ks_vals else 0.0
    ks_range = ks_max - ks_min

    def safe_ratio(num: float, den: float) -> float:
        return 0.0 if den == 0 else num / den

    ks_term = safe_ratio(ks_mid, ks_max)
    alpha = 1.0 if ks_term == 0 else max(safe_ratio(dc_mid, dc_max), safe_ratio(bc_mid, bc_max)) / ks_term

    fused_mass = {}
    for v in nodes:
        fused_mass[v] = (
            epsilon * safe_ratio(dc[v], dc_max)
            + alpha * safe_ratio(ks[v], ks_max)
            + (1.0 - epsilon) * safe_ratio(bc[v], bc_max)
        )

    sp = {src: lengths for src, lengths in nx.all_pairs_shortest_path_length(H, cutoff=R)}
    scores: Dict[Hashable, float] = {v: 0.0 for v in nodes}

    for i in nodes:
        lengths_i = sp.get(i, {})
        for j, dij in lengths_i.items():
            if i == j or dij <= 0 or dij > R:
                continue

            if ks_range == 0:
                cij = 1.0
            else:
                cij = math.exp((ks[i] - ks[j]) / ks_range)

            scores[i] += (cij * fused_mass[i] * fused_mass[j]) / (dij ** 2)

    if return_details:
        details = {
            "graph": H,
            "R": R,
            "epsilon": epsilon,
            "alpha": alpha,
            "dc": dc,
            "ks": ks,
            "bc": bc,
            "fused_mass": fused_mass,
        }
        return scores, details

    return scores


def run_dkbc(bundle, *, params=None, seed=42):
    t0 = time.time()
    G = bundle["graph_nx"]

    epsilon = 0.5 if params is None else params.get("epsilon", 0.5)
    radius_mode = "paper_default" if params is None else params.get("radius_mode", "paper_default")
    R = None if params is None else params.get("R", None)

    score_dict = compute_dkbc(
        G,
        epsilon=epsilon,
        R=R,
        radius_mode=radius_mode,
        betweenness_normalized=True,
        return_details=False,
    )

    return finalize_result(
        "dkbc",
        "gravity",
        {str(k): float(v) for k, v in score_dict.items()},
        bundle["node_list"],
        t0,
        params={"epsilon": epsilon, "R": R, "radius_mode": radius_mode},
    )


def detect_communities_nx(G, method="louvain", seed=42):
    H = ensure_simple_undirected_graph(G)
    if H.number_of_nodes() == 0:
        return []
    if method == "louvain":
        try:
            return [set(c) for c in nx.community.louvain_communities(H, seed=seed)]
        except Exception:
            pass
    return [set(c) for c in nx.community.greedy_modularity_communities(H)]


def communities_to_membership(communities, nodes):
    node_to_comm = {}
    for cid, comm in enumerate(communities):
        for n in comm:
            node_to_comm[n] = cid
    start = len(communities)
    for i, n in enumerate(nodes):
        if n not in node_to_comm:
            node_to_comm[n] = start + i
    return node_to_comm


def modularity_from_partition_fast(M, M_internal, d_comm):
    if M <= 0:
        return 0.0
    d2 = np.sum(np.asarray(d_comm, dtype=float) ** 2)
    return (M_internal / M) - (d2 / (4.0 * M * M))


def precompute_mv_terms(G, communities):
    nodes = list(G.nodes())
    node_to_comm = communities_to_membership(communities, nodes)
    C = max(node_to_comm.values()) + 1 if nodes else 0

    k_total = {n: float(G.degree(n)) for n in nodes}
    M = float(G.number_of_edges())

    d_comm = np.zeros(C, dtype=float)
    for n in nodes:
        d_comm[node_to_comm[n]] += k_total[n]

    k_to_comm = {n: {} for n in nodes}
    k_internal = {n: 0.0 for n in nodes}
    M_internal = 0.0

    for u, v in G.edges():
        cu, cv = node_to_comm[u], node_to_comm[v]
        k_to_comm[u][cv] = k_to_comm[u].get(cv, 0.0) + 1.0
        k_to_comm[v][cu] = k_to_comm[v].get(cu, 0.0) + 1.0
        if cu == cv:
            k_internal[u] += 1.0
            k_internal[v] += 1.0
            M_internal += 1.0

    Q_full = modularity_from_partition_fast(M, M_internal, d_comm)
    return {
        "nodes": nodes,
        "node_to_comm": node_to_comm,
        "M": M,
        "M_internal": M_internal,
        "d_comm": d_comm,
        "k_total": k_total,
        "k_internal": k_internal,
        "k_to_comm": k_to_comm,
        "Q_full": Q_full,
        "n_communities": int(len(d_comm)),
    }


def modularity_after_removal_closed_form(pre, node):
    M = pre["M"]
    ki = pre["k_total"][node]
    if M - ki <= 0:
        return 0.0

    M_internal = pre["M_internal"]
    k_internal_i = pre["k_internal"][node]
    d_comm = pre["d_comm"]
    ci = pre["node_to_comm"][node]
    k_to_comm_i = pre["k_to_comm"][node]

    sum_sq = 0.0
    for c in range(len(d_comm)):
        h_ic = k_to_comm_i.get(c, 0.0) + (ki if c == ci else 0.0)
        val = d_comm[c] - h_ic
        sum_sq += val * val

    return ((M_internal - k_internal_i) / (M - ki)) - (sum_sq / (4.0 * (M - ki) * (M - ki)))


def modularity_vitality_scores_closed_form(G, partition_method="louvain", communities=None, seed=42, return_dict=True):
    H = ensure_simple_undirected_graph(G)
    if communities is None:
        communities = detect_communities_nx(H, method=partition_method, seed=seed)
    pre = precompute_mv_terms(H, communities)
    Q_full = pre["Q_full"]
    scores = {}
    for node in pre["nodes"]:
        scores[node] = float(Q_full - modularity_after_removal_closed_form(pre, node))
    if return_dict:
        return scores, communities, pre
    return np.array([scores[n] for n in pre["nodes"]], dtype=float), communities, pre


def run_mv(bundle, *, params=None, seed=42):
    t0 = time.time()
    G = bundle["graph_nx"]
    partition_method = "louvain" if params is None else params.get("partition_method", "louvain")
    scores, communities, pre = modularity_vitality_scores_closed_form(
        G, partition_method=partition_method, communities=None, seed=seed, return_dict=True
    )
    return finalize_result(
        "mv",
        "community",
        {str(k): float(v) for k, v in scores.items()},
        bundle["node_list"],
        t0,
        params={"partition_method": partition_method, "n_communities": len(communities)},
        deterministic=False,
    )


def detect_communities(
    G: nx.Graph,
    method: str = "louvain",
    seed: int = 42,
) -> Dict[Hashable, int]:
    method = method.lower()
    H = ensure_simple_undirected_graph(G)

    if H.number_of_nodes() == 0:
        return {}

    if method == "louvain":
        communities = nx.community.louvain_communities(H, seed=seed)
    elif method == "label_propagation":
        communities = list(nx.community.label_propagation_communities(H))
    else:
        raise ValueError(f"Unsupported community detection method: {method}")

    node_to_comm = {}
    for cid, comm_nodes in enumerate(communities):
        for node in comm_nodes:
            node_to_comm[node] = cid
    return node_to_comm


def compute_don(G: nx.Graph) -> Dict[Hashable, int]:
    H = ensure_simple_undirected_graph(G)
    deg = dict(H.degree())
    don = {}
    for i in H.nodes():
        Di = deg[i]
        don[i] = sum(1 for j in H.neighbors(i) if Di >= deg[j])
    return don


def community_edge_stats(G: nx.Graph, node_to_comm: Dict[Hashable, int]):
    H = ensure_simple_undirected_graph(G)
    comm_to_nodes = defaultdict(set)
    for node, cid in node_to_comm.items():
        comm_to_nodes[cid].add(node)

    internal_edges = defaultdict(int)
    external_edges = defaultdict(int)

    for u, v in H.edges():
        cu = node_to_comm[u]
        cv = node_to_comm[v]
        if cu == cv:
            internal_edges[cu] += 1
        else:
            external_edges[cu] += 1
            external_edges[cv] += 1

    return internal_edges, external_edges, comm_to_nodes


def compute_community_coefficients(G: nx.Graph, node_to_comm: Dict[Hashable, int]) -> Dict[int, float]:
    internal_edges, external_edges, comm_to_nodes = community_edge_stats(G, node_to_comm)
    alpha_comm = {}
    for cid in comm_to_nodes:
        ein = internal_edges[cid]
        eout = external_edges[cid]
        denom = ein + eout
        alpha_comm[cid] = 0.0 if denom == 0 else ein / denom
    return alpha_comm


def compute_boundary_popularity(
    G: nx.Graph,
    node_to_comm: Dict[Hashable, int],
    alpha_comm: Dict[int, float],
) -> Dict[Hashable, float]:
    H = ensure_simple_undirected_graph(G)

    comm_to_nodes = defaultdict(set)
    for node, cid in node_to_comm.items():
        comm_to_nodes[cid].add(node)

    comm_size = {cid: len(nodes) for cid, nodes in comm_to_nodes.items()}
    Cmax = max(comm_size.values()) if comm_size else 1

    fc = {}
    for i in H.nodes():
        ci = node_to_comm[i]
        alpha_i = alpha_comm[ci]
        neighbors = list(H.neighbors(i))
        dout = sum(1 for j in neighbors if node_to_comm[j] != ci)

        if dout == 0:
            fc[i] = 0.0
            continue

        other_comms = sorted({node_to_comm[j] for j in neighbors if node_to_comm[j] != ci})

        value = 0.0
        for cj in other_comms:
            value += alpha_i * (1.0 + (comm_size[ci] + comm_size[cj]) / (2.0 * Cmax))

        fc[i] = value

    return fc


def compute_mdc(
    G: nx.Graph,
    community_method: str = "louvain",
    seed: int = 42,
    return_details: bool = False,
):
    H = ensure_simple_undirected_graph(G)

    if H.number_of_nodes() == 0:
        return ({}, {}) if return_details else {}

    node_to_comm = detect_communities(H, method=community_method, seed=seed)
    alpha_comm = compute_community_coefficients(H, node_to_comm)
    don = compute_don(H)
    fc = compute_boundary_popularity(H, node_to_comm, alpha_comm)

    mdc = {}
    for i in H.nodes():
        ci = node_to_comm[i]
        alpha_i = alpha_comm[ci]
        mdc[i] = (1.0 - alpha_i) * don[i] + alpha_i * fc[i]

    if return_details:
        details = {
            "graph": H,
            "node_to_comm": node_to_comm,
            "alpha_comm": alpha_comm,
            "don": don,
            "fc": fc,
            "community_method": community_method,
        }
        return mdc, details

    return mdc


def run_mdc(bundle, *, params=None, seed=42):
    t0 = time.time()
    G = bundle["graph_nx"]
    community_method = "louvain" if params is None else params.get("community_method", "louvain")
    scores = compute_mdc(G, community_method=community_method, seed=seed, return_details=False)
    return finalize_result(
        "mdc",
        "community",
        {str(k): float(v) for k, v in scores.items()},
        bundle["node_list"],
        t0,
        params={"community_method": community_method},
        deterministic=False,
    )


# ============================================================
# LASPN بهینه وفادار به کد متلب رسمی (Xiao et al., AI Review, 2024)
# https://github.com/influentialnodes/LASPN
# بهینه‌سازی: BFS محلی + نمونه‌گیری ASP برای گراف‌های بزرگ
# ============================================================
import math
import time
import numpy as np
import networkx as nx
from collections import deque


def compute_laspn_optimized(G: nx.Graph, L: int = 3, alpha: float = 0.33,
                            beta_coef: float = 0.33, gamma: float = 0.33,
                            damping: float = 0.5, asp_sample: int = 100,
                            verbose: bool = False) -> dict:
    """
    LASPN بهینه وفادار به کد متلب رسمی.

    تعریف ۱: phi_local = degree(v) / N
    تعریف ۲: phi_semi = (1/K) * sum sqrt(w*b) / ((b+c)*e)
    تعریف ۳: phi_lrasp = ΔSZ * exp(ΔASP * ψ^(2L))
    تعریف ۴: LASPN = α*phi_local + β*phi_semi + γ*phi_lrasp
    """
    nodes = sorted(G.nodes())
    N = len(nodes)
    if N == 0:
        return {}
    M = G.number_of_edges()
    deg = dict(G.degree())
    adj = {n: list(G.neighbors(n)) for n in nodes}
    rng = np.random.RandomState(42)

    def ro(u, v):
        du, dv = deg[u], deg[v]
        s = du + dv
        return (2.0 * du * dv) / s if s > 0 else 0.0

    if verbose:
        print(f"LASPN: N={N}, M={M}, L={L}")
    t0 = time.time()
    scores = {}
    rpt = max(1, N // 20)

    for idx, v in enumerate(nodes):
        if verbose and (idx % rpt == 0 or idx == N - 1):
            el = time.time() - t0
            eta = el / max(1, idx) * (N - idx - 1) if idx > 0 else 0
            print(f"  [{(idx+1)/N*100:5.1f}%] {idx+1}/{N} | {el:.0f}s | ~{eta:.0f}s")

        # BFS محلی تا سطح L
        dist_v = {v: 0}
        parent_v = {v: None}
        q = deque([(v, 0)])
        level_lists = [[] for _ in range(L + 1)]
        while q:
            nd, dp = q.popleft()
            if dp >= L:
                continue
            for nb in adj[nd]:
                if nb not in dist_v:
                    dist_v[nb] = dp + 1
                    parent_v[nb] = nd
                    level_lists[dp + 1].append(nb)
                    q.append((nb, dp + 1))

        all_nbrs = []
        for l in range(1, L + 1):
            all_nbrs.extend(level_lists[l])
        n_nbrs = len(all_nbrs)

        # === تعریف ۱: تاثیر محلی ===
        phi_local = deg[v] / N

        # === تعریف ۲: تاثیر نیمه‌محلی ===
        phi_semi = 0.0
        if n_nbrs > 0:
            total = 0.0
            for l in range(1, L + 1):
                for u in level_lists[l]:
                    nd = u
                    w_prod = 1.0
                    while parent_v[nd] is not None:
                        w_prod *= ro(nd, parent_v[nd])
                        nd = parent_v[nd]
                    w_vu = w_prod * (damping ** (l + 1))
                    b, c = deg[v], deg[u]
                    denom = (b + c) * l
                    if denom > 0:
                        total += math.sqrt(w_vu * b) / denom
            phi_semi = total / n_nbrs

        # === تعریف ۳: LRASP ===
        phi_lrasp = 0.0
        sg_set = set(dist_v.keys())
        Nv = len(sg_set)

        if Nv >= 3:
            E_with = sum(1 for u in sg_set for w in adj[u] if w in sg_set and u < w)

            sg_list = list(sg_set)
            sample_nodes = sg_list if Nv <= asp_sample else list(rng.choice(sg_list, asp_sample, replace=False))

            asp_sum = 0.0
            asp_pairs = 0
            diam = 1.0
            for src in sample_nodes:
                visited = {src: 0}
                bq = deque([src])
                while bq:
                    nd = bq.popleft()
                    for nb in adj[nd]:
                        if nb in sg_set and nb not in visited:
                            visited[nb] = visited[nd] + 1
                            bq.append(nb)
                for tgt, length in visited.items():
                    if src != tgt:
                        asp_sum += length
                        asp_pairs += 1
                        if length > diam:
                            diam = length
            ASP_Gv = asp_sum / asp_pairs if asp_pairs > 0 else 0.0

            sg_without = sg_set - {v}
            Nvv = len(sg_without)
            if Nvv >= 2:
                E_without = sum(1 for u in sg_without for w in adj[u] if w in sg_without and u < w)

                sw_list = list(sg_without)
                sample_w = sw_list if Nvv <= asp_sample else list(rng.choice(sw_list, asp_sample, replace=False))

                dvv_sum = 0.0
                dvv_pairs = 0
                for src in sample_w:
                    visited = {src: 0}
                    bq = deque([src])
                    while bq:
                        nd = bq.popleft()
                        for nb in adj[nd]:
                            if nb in sg_without and nb not in visited:
                                visited[nb] = visited[nd] + 1
                                bq.append(nb)
                    for tgt, length in visited.items():
                        if src != tgt:
                            dvv_sum += length
                            dvv_pairs += 1

                expected = len(sample_w) * (Nvv - 1) if len(sample_w) < Nvv else Nvv * (Nvv - 1)
                disconnected = max(0, expected - dvv_pairs)
                dvv_sum += disconnected * diam
                ASP_Gvv = dvv_sum / expected if expected > 0 else 0.0

                delta_asp = abs(ASP_Gv - ASP_Gvv) / ASP_Gv if ASP_Gv > 0 else 0.0
                R0 = N * M
                R1 = E_with * Nv
                R2 = E_without * Nvv
                Siz = abs(R1 - R2) / R1 if R1 > 0 else 0.0
                psi = R1 / R0 if R0 > 0 else 0.0
                phi_lrasp = Siz * math.exp(delta_asp * (psi ** (2 * L)))

        scores[str(v)] = alpha * phi_local + beta_coef * phi_semi + gamma * phi_lrasp

    if verbose:
        print(f"  Done: {time.time()-t0:.1f}s")
    return scores


def run_laspn(bundle, *, params=None, seed=42):
    t0 = time.time()
    G = bundle["graph_nx"]
    cfg = {"L": 3, "asp_sample": 100, "alpha": 0.33, "beta": 0.33, "gamma": 0.33}
    if params:
        cfg.update(params)

    N = G.number_of_nodes()
    L = int(cfg["L"])
    # گراف‌های بزرگ‌تر از ۵۰۰۰ نود با L=2 اجرا می‌شن
    if N > 5000 and L > 2:
        L = 2

    score_dict = compute_laspn_optimized(
        G, L=L,
        alpha=float(cfg["alpha"]),
        beta_coef=float(cfg["beta"]),
        gamma=float(cfg["gamma"]),
        asp_sample=int(cfg.get("asp_sample", 100)),
        verbose=(N > 1000),
    )
    return finalize_result(
        "laspn", "neighborhood", score_dict,
        bundle["node_list"], t0,
        params={"L": L, "asp_sample": cfg.get("asp_sample", 100),
                "implementation": "laspn_optimized_faithful"},
    )


# به‌روزرسانی رجیستری
if "METHODS_REGISTRY" in globals() and "laspn" in METHODS_REGISTRY:
    METHODS_REGISTRY["laspn"]["runner"] = run_laspn
if "METHOD_REGISTRY_V2" in globals() and "laspn" in METHOD_REGISTRY_V2:
    METHOD_REGISTRY_V2["laspn"]["runner"] = run_laspn
print("LASPN override: optimized faithful version active")
print("  - faithful to MATLAB (WSLC_Metric.m)")
print("  - BFS-only, no all_pairs_shortest_path")
print("  - ASP sampling for subgraphs > 100 nodes")
print("  - auto L=2 for graphs > 5000 nodes")


METHODS_REGISTRY = {
    "dc":         {"runner": run_dc,         "mode": "classical", "family": "neighborhood"},
    "h":          {"runner": run_h,          "mode": "classical", "family": "neighborhood"},
    "nd":         {"runner": run_nd,         "mode": "classical", "family": "neighborhood"},
    "slc":        {"runner": run_slc,        "mode": "classical", "family": "neighborhood"},
    "laspn":      {"runner": run_laspn,      "mode": "classical", "family": "neighborhood"},

    "bc":         {"runner": run_bc,         "mode": "classical", "family": "global"},
    "cc":         {"runner": run_cc,         "mode": "classical", "family": "global"},
    "pr":         {"runner": run_pr,         "mode": "classical", "family": "global"},

    "ks":         {"runner": run_ks,         "mode": "classical", "family": "core"},

    "glc":        {"runner": run_glc,        "mode": "classical", "family": "hybrid"},

    "cagm_fixed": {"runner": run_cagm_fixed, "mode": "classical", "family": "gravity"},
    "dkbc":       {"runner": run_dkbc,       "mode": "classical", "family": "gravity"},

    "mv":         {"runner": run_mv,         "mode": "classical", "family": "community"},
    "mdc":        {"runner": run_mdc,        "mode": "classical", "family": "community"},
}

print("Registered methods:", list(METHODS_REGISTRY.keys()))


def run_one_method(bundle, method_id, *, protocol="classical", params=None, seed=42, device="cpu"):
    entry = METHODS_REGISTRY[method_id]
    runner = entry["runner"]
    result = runner(bundle, params=params, seed=seed)
    return result


def save_method_outputs(bundle, result):
    dataset_name = bundle["dataset_name"]
    method = result["method"]
    protocol = result["meta"]["protocol"]

    base = SCORES_DIR / dataset_name / method / protocol
    base.mkdir(parents=True, exist_ok=True)

    scores_df = scores_to_rank_df(result["scores"], bundle["node_list"])
    scores_df.to_csv(base / "scores.csv", index=False)
    save_json(result["meta"], base / "meta.json")

    metrics_df = evaluate_method_on_bundle(result, bundle)
    metrics_df.to_csv(METRICS_DIR / f"{dataset_name}__{method}__{protocol}.csv", index=False)

    return scores_df, metrics_df


def run_dataset_benchmark(bundle, method_ids=None, seed=42, device="cpu"):
    if method_ids is None:
        method_ids = METHOD_IDS

    all_metrics = []

    print("=" * 80)
    print("Dataset:", bundle["dataset_name"])
    print("Nodes:", bundle["meta"]["n_nodes"], "| Edges:", bundle["meta"]["n_edges"])
    print("Betas:", bundle["beta_cols"])
    print("=" * 80)

    for method_id in method_ids:
        print(f"[RUN] {method_id:12s}")
        try:
            result = run_one_method(bundle, method_id, protocol="classical", seed=seed, device=device)
            _, metrics_df = save_method_outputs(bundle, result)
            all_metrics.append(metrics_df)
            print(f"      done | total_time={result['meta']['total_time_sec']:.3f}s")
        except Exception as e:
            print(f"      FAILED | {type(e).__name__}: {e}")

    if len(all_metrics) > 0:
        return pd.concat(all_metrics, ignore_index=True)
    return pd.DataFrame()


def run_all_datasets(dataset_dir=DATASET_DIR, method_ids=None, seed=42, device="cpu"):
    files = discover_excel_datasets(dataset_dir)
    all_metrics = []

    for fp in files:
        try:
            bundle = load_excel_dataset(fp)
            metrics_df = run_dataset_benchmark(bundle, method_ids=method_ids, seed=seed, device=device)
            if len(metrics_df) > 0:
                all_metrics.append(metrics_df)
        except Exception as e:
            print(f"[DATASET FAILED] {fp.name} | {type(e).__name__}: {e}")
        gc.collect()

    if len(all_metrics) == 0:
        return pd.DataFrame()

    full_df = pd.concat(all_metrics, ignore_index=True)
    full_df.to_csv(METRICS_DIR / "all_metrics_raw.csv", index=False)
    return full_df


def aggregate_main_results(metrics_df):
    if metrics_df.empty:
        return pd.DataFrame()

    agg = (
        metrics_df
        .groupby(["method", "family", "protocol"], as_index=False)
        .agg(
            mean_tau=("tau", "mean"),
            std_tau=("tau", "std"),
            mean_spearman=("spearman", "mean"),
            mean_jaccard_1=("jaccard_1", "mean"),
            mean_jaccard_5=("jaccard_5", "mean"),
            mean_jaccard_10=("jaccard_10", "mean"),
            mean_monotonicity=("monotonicity", "mean"),
            mean_total_time=("total_time_sec", "mean"),
        )
        .sort_values("mean_tau", ascending=False)
        .reset_index(drop=True)
    )
    return agg


def aggregate_dataset_method_tau(metrics_df):
    if metrics_df.empty:
        return pd.DataFrame()
    return (
        metrics_df
        .groupby(["dataset", "method"], as_index=False)
        .agg(mean_tau=("tau", "mean"))
    )


# Quick smoke test on one dataset
files = discover_excel_datasets(DATASET_DIR)
if len(files) == 0:
    print("No Excel datasets found.")
else:
    bundle = load_excel_dataset(files[0])
    test_methods = ["dc", "h", "nd", "slc", "bc", "cc", "pr", "ks", "glc", "cagm_fixed", "dkbc", "mv", "mdc", "laspn"]
    metrics_df = run_dataset_benchmark(bundle, method_ids=test_methods, seed=42, device="cpu")
    display(metrics_df.head())
    display(aggregate_main_results(metrics_df))

# اجرای کامل همه روش‌های ساختاری روی همه دیتاست‌ها
structural_metrics = run_all_datasets(
    dataset_dir=DATASET_DIR,
    method_ids=None,  # همه روش‌های رجیستری
    seed=42,
    device="cpu"
)

print(f'\nتعداد کل ردیف‌های معیار: {len(structural_metrics)}')
print(f'روش‌ها: {structural_metrics["method"].unique().tolist() if not structural_metrics.empty else []}')
print(f'دیتاست‌ها: {structural_metrics["dataset"].unique().tolist() if not structural_metrics.empty else []}')

# خواندن نتایج روش‌های یادگیری از فایل‌های اکسل خروجی نوت‌بوک‌های مستقل

LEARNING_RESULT_FILES = {
    'mrcnn': OUTPUT_DIR.parent / 'mrcnn_framework_outputs' / 'mrcnn_node_scores.csv',
    'agnn':  OUTPUT_DIR.parent / 'agnn_framework_outputs' / 'agnn_all_results.xlsx',
    'cnini': OUTPUT_DIR.parent / 'cnini_framework_outputs' / 'cnini_framework_outputs.xlsx',
    'eml':   OUTPUT_DIR.parent / 'eml_outputs' / 'eml_all_results.xlsx',
}

# اگر مسیرها متفاوته، اینجا تنظیم کنید:
# LEARNING_RESULT_FILES['mrcnn'] = Path('/path/to/mrcnn_node_scores.csv')

print('بررسی فایل‌های نتایج یادگیری:')
for method, path in LEARNING_RESULT_FILES.items():
    exists = path.exists() if path else False
    print(f'  {method:8s}: {"✓" if exists else "✗ پیدا نشد"} — {path}')

def read_learning_scores_mrcnn(path, dataset_dir):
    """خواندن امتیازهای ام‌آرسی‌ان‌ان و محاسبه معیارها"""
    if not path.exists():
        print(f'فایل پیدا نشد: {path}')
        return pd.DataFrame()
    df = pd.read_csv(path, dtype={'node_id': str})
    all_metrics = []
    for ds_name in df['dataset'].unique():
        ds_df = df[df['dataset'] == ds_name]
        scores = dict(zip(ds_df['node_id'].astype(str), ds_df['mrcnn_score'].astype(float)))
        sir_path = dataset_dir / f'{ds_name}.xlsx'
        if not sir_path.exists():
            continue
        try:
            sir_df = pd.read_excel(sir_path, sheet_name='SIR')
            node_col = 'Node' if 'Node' in sir_df.columns else sir_df.columns[0]
            sir_df = sir_df.rename(columns={node_col: 'node_id'})
            sir_df['node_id'] = sir_df['node_id'].astype(str)
            beta_cols = [c for c in sir_df.columns if c.startswith('Beta')]
            for beta in beta_cols:
                sub = sir_df[['node_id', beta]].dropna()
                sir_scores = dict(zip(sub['node_id'], sub[beta].astype(float)))
                common = sorted(set(scores) & set(sir_scores))
                if len(common) < 3:
                    continue
                p = [scores[n] for n in common]
                s = [sir_scores[n] for n in common]
                tau, _ = stats.kendalltau(p, s)
                all_metrics.append({
                    'dataset': ds_name, 'method': 'mrcnn', 'family': 'learning',
                    'protocol': 'transfer', 'beta': beta, 'seed': 42,
                    'tau': float(tau) if tau == tau else np.nan,
                    'n_common': len(common),
                })
        except Exception as e:
            print(f'  خطا در {ds_name}: {e}')
    return pd.DataFrame(all_metrics)


def read_learning_results_xlsx(path, method_id, tau_col):
    """خواندن نتایج از فایل اکسل (ای‌جی‌ان‌ان، سی‌نینی، ای‌ام‌ال)"""
    if not path.exists():
        print(f'فایل پیدا نشد: {path}')
        return pd.DataFrame()
    try:
        df = pd.read_excel(path)
    except Exception:
        df = pd.read_excel(path, sheet_name=0)
    if tau_col not in df.columns:
        print(f'ستون {tau_col} در فایل {path.name} پیدا نشد')
        print(f'  ستون‌های موجود: {list(df.columns)}')
        return pd.DataFrame()
    rows = []
    for _, r in df.iterrows():
        rows.append({
            'dataset': str(r.get('dataset', '')),
            'method': method_id,
            'family': 'learning',
            'protocol': 'transfer',
            'beta': str(r.get('beta_col', r.get('beta', ''))),
            'seed': 42,
            'tau': float(r[tau_col]) if pd.notna(r[tau_col]) else np.nan,
            'n_common': int(r.get('n_common', 0)) if pd.notna(r.get('n_common', np.nan)) else 0,
        })
    return pd.DataFrame(rows)

print('توابع خواندن آماده')

# خواندن نتایج هر روش یادگیری
learning_dfs = []

# ام‌آرسی‌ان‌ان
p = LEARNING_RESULT_FILES.get('mrcnn')
if p and p.exists():
    mrcnn_df = read_learning_scores_mrcnn(p, DATASET_DIR)
    if not mrcnn_df.empty:
        learning_dfs.append(mrcnn_df)
        print(f'ام‌آرسی‌ان‌ان: {len(mrcnn_df)} ردیف از {mrcnn_df["dataset"].nunique()} دیتاست')

# ای‌جی‌ان‌ان
p = LEARNING_RESULT_FILES.get('agnn')
if p and p.exists():
    agnn_df = read_learning_results_xlsx(p, 'agnn', 'AGNN_tau')
    if not agnn_df.empty:
        learning_dfs.append(agnn_df)
        print(f'ای‌جی‌ان‌ان: {len(agnn_df)} ردیف از {agnn_df["dataset"].nunique()} دیتاست')

# سی‌نینی
p = LEARNING_RESULT_FILES.get('cnini')
if p and p.exists():
    cnini_df = read_learning_results_xlsx(p, 'cnini', 'CNINI_tau')
    if not cnini_df.empty:
        learning_dfs.append(cnini_df)
        print(f'سی‌نینی: {len(cnini_df)} ردیف از {cnini_df["dataset"].nunique()} دیتاست')

# ای‌ام‌ال
p = LEARNING_RESULT_FILES.get('eml')
if p and p.exists():
    eml_df = read_learning_results_xlsx(p, 'eml', 'EML_tau')
    if not eml_df.empty:
        learning_dfs.append(eml_df)
        print(f'ای‌ام‌ال: {len(eml_df)} ردیف از {eml_df["dataset"].nunique()} دیتاست')

if learning_dfs:
    learning_metrics = pd.concat(learning_dfs, ignore_index=True)
    print(f'\nمجموع نتایج یادگیری: {len(learning_metrics)} ردیف')
else:
    learning_metrics = pd.DataFrame()
    print('هیچ نتیجه‌ای از روش‌های یادگیری پیدا نشد')

# یکسان‌سازی ستون‌ها و ادغام

# نتایج ساختاری
if not structural_metrics.empty:
    struct_df = structural_metrics.copy()
    # یکسان‌سازی نام ستون‌ها
    if 'tau' not in struct_df.columns and 'kendall_tau' in struct_df.columns:
        struct_df = struct_df.rename(columns={'kendall_tau': 'tau'})
    if 'beta' not in struct_df.columns and 'beta_col' in struct_df.columns:
        struct_df = struct_df.rename(columns={'beta_col': 'beta'})
else:
    struct_df = pd.DataFrame()

# ادغام
common_cols = ['dataset', 'method', 'family', 'protocol', 'beta', 'seed', 'tau', 'n_common']

parts = []
if not struct_df.empty:
    for col in common_cols:
        if col not in struct_df.columns:
            struct_df[col] = np.nan
    parts.append(struct_df[common_cols])

if not learning_metrics.empty:
    for col in common_cols:
        if col not in learning_metrics.columns:
            learning_metrics[col] = np.nan
    parts.append(learning_metrics[common_cols])

if parts:
    all_metrics = pd.concat(parts, ignore_index=True)
else:
    all_metrics = pd.DataFrame(columns=common_cols)

print(f'مجموع کل: {len(all_metrics)} ردیف')
print(f'روش‌ها ({all_metrics["method"].nunique()}): {sorted(all_metrics["method"].unique())}')
print(f'دیتاست‌ها ({all_metrics["dataset"].nunique()}): {sorted(all_metrics["dataset"].unique())}')

# جدول خلاصه: میانگین تاو هر روش در هر دیتاست

if not all_metrics.empty:
    summary = all_metrics.groupby(['dataset', 'method'])['tau'].agg(['mean', 'std']).reset_index()
    summary.columns = ['dataset', 'method', 'tau_mean', 'tau_std']

    # جدول محوری: ردیف = دیتاست، ستون = روش
    pivot = summary.pivot(index='dataset', columns='method', values='tau_mean')
    pivot = pivot.round(4)

    print('جدول اصلی بنچمارک — میانگین تاو کندال:')
    display(pivot)

    # بهترین روش در هر دیتاست
    print('\nبهترین روش در هر دیتاست:')
    for ds in pivot.index:
        best = pivot.loc[ds].idxmax()
        val = pivot.loc[ds].max()
        print(f'  {ds:30s} → {best:12s} (تاو = {val:.4f})')

    # میانگین کلی هر روش
    print('\nمیانگین کلی هر روش:')
    method_avg = pivot.mean().sort_values(ascending=False)
    for method, val in method_avg.items():
        print(f'  {method:12s}: {val:.4f}')
else:
    print('نتایجی موجود نیست')

# ذخیره نتایج نهایی

if not all_metrics.empty:
    # فایل خام
    raw_path = OUTPUT_DIR / 'all_methods_raw_metrics.csv'
    all_metrics.to_csv(raw_path, index=False)
    print(f'ذخیره شد: {raw_path}')

    # فایل خلاصه
    summary_path = OUTPUT_DIR / 'all_methods_summary.csv'
    summary.to_csv(summary_path, index=False)
    print(f'ذخیره شد: {summary_path}')

    # جدول محوری
    pivot_path = OUTPUT_DIR / 'benchmark_pivot_table.csv'
    pivot.to_csv(pivot_path)
    print(f'ذخیره شد: {pivot_path}')

    # فایل اکسل کامل
    xlsx_path = OUTPUT_DIR / 'benchmark_complete_results.xlsx'
    with pd.ExcelWriter(xlsx_path, engine='openpyxl') as writer:
        all_metrics.to_excel(writer, sheet_name='Raw', index=False)
        summary.to_excel(writer, sheet_name='Summary', index=False)
        pivot.to_excel(writer, sheet_name='Pivot')
    print(f'ذخیره شد: {xlsx_path}')

    print(f'\nتمام. {len(all_metrics)} ردیف معیار از {all_metrics["method"].nunique()} روش و {all_metrics["dataset"].nunique()} دیتاست.')


from typing import Any

def make_protocol(
    mode="unsupervised_rank",
    target_beta=None,
    train_ratio=0.6,
    val_ratio=0.2,
    test_ratio=0.2,
    split_seed=42,
    reuse_pretrained=False,
):
    return {
        "mode": mode,
        "target_beta": target_beta,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "split_seed": split_seed,
        "reuse_pretrained": reuse_pretrained,
    }

def make_assets(
    root_dir=None,
    repo_zip=None,
    repo_extract_dir=None,
    cache_dir=None,
    checkpoint_dir=None,
    extra_files=None,
):
    return {
        "root_dir": root_dir,
        "repo_zip": repo_zip,
        "repo_extract_dir": repo_extract_dir,
        "cache_dir": cache_dir,
        "checkpoint_dir": checkpoint_dir,
        "extra_files": extra_files or {},
    }

def package_result(method_id, family, bundle, scores, node_order=None, meta=None):
    return {
        "method_id": method_id,
        "family": family,
        "dataset": bundle["dataset_name"],
        "scores": {str(k): safe_float(v) for k, v in scores.items()},
        "node_order": [str(x) for x in (node_order or list(scores.keys()))],
        "meta": meta or {},
    }

def validate_protocol(protocol, require_beta=False):
    if protocol is None:
        raise ValueError("protocol is required for this method")
    if require_beta and not protocol.get("target_beta"):
        raise ValueError("protocol['target_beta'] is required for this method")

def validate_assets(assets, required_keys=None, method_name="method"):
    if assets is None:
        raise ValueError(f"{method_name} requires assets")
    required_keys = required_keys or []
    missing = [k for k in required_keys if not assets.get(k)]
    if missing:
        raise ValueError(f"{method_name} is missing required asset keys: {missing}")
    return True

def build_basic_struct_features(bundle):
    G = bundle["graph_nx"]
    nodes = list(bundle["node_list"])

    deg = get_degree_dict(bundle)
    h_scores = {str(k): safe_float(v) for k, v in run_h(bundle)["scores"].items()}
    nd_scores = {str(k): safe_float(v) for k, v in run_nd(bundle)["scores"].items()}
    slc_scores = {str(k): safe_float(v) for k, v in run_slc(bundle)["scores"].items()}
    pr_scores = {str(k): safe_float(v) for k, v in run_pr(bundle)["scores"].items()}
    ks_scores = {str(k): safe_float(v) for k, v in run_ks(bundle)["scores"].items()}
    cc_scores = {str(k): safe_float(v) for k, v in run_cc(bundle)["scores"].items()}

    rows = []
    for n in nodes:
        s = str(n)
        rows.append({
            "node": s,
            "degree": safe_float(deg.get(n, deg.get(s, 0.0))),
            "h": h_scores.get(s, 0.0),
            "nd": nd_scores.get(s, 0.0),
            "slc": slc_scores.get(s, 0.0),
            "pr": pr_scores.get(s, 0.0),
            "ks": ks_scores.get(s, 0.0),
            "cc": cc_scores.get(s, 0.0),
        })
    return pd.DataFrame(rows)


ASSET_TEMPLATES = {
    "agnn": make_assets(
        repo_zip="AGNN-main.zip",
        repo_extract_dir=str(OUTPUT_DIR / "assets" / "agnn_src"),
        checkpoint_dir=str(OUTPUT_DIR / "assets" / "agnn_ckpts"),
        extra_files={
            "source_adj": "adj_BA.npy",
            "source_label": "lable_BA_1000_4.npy",
        },
    ),
    "mrcnn": make_assets(
        repo_zip="Multi-channel-RCNN-main.zip",
        repo_extract_dir=str(OUTPUT_DIR / "assets" / "mrcnn_src"),
        checkpoint_dir=str(OUTPUT_DIR / "assets" / "mrcnn_ckpts"),
        extra_files={
            "train_label_csv": "BA_1000_4.csv",
        },
    ),
    "cnini": make_assets(
        repo_zip="REFINE-main.zip",
        repo_extract_dir=str(OUTPUT_DIR / "assets" / "cnini_src"),
        cache_dir=str(OUTPUT_DIR / "assets" / "cnini_cache"),
        checkpoint_dir=str(OUTPUT_DIR / "assets" / "cnini_models"),
        extra_files={},
    ),
}

def prepare_method_asset_dirs(method_id, assets=None):
    assets = dict(ASSET_TEMPLATES.get(method_id, {}), **(assets or {}))
    for key in ["repo_extract_dir", "cache_dir", "checkpoint_dir"]:
        p = assets.get(key)
        if p:
            Path(p).mkdir(parents=True, exist_ok=True)
    return assets

display(pd.DataFrame([
    {"method": k, **v, "extra_files": json.dumps(v.get("extra_files", {}))}
    for k, v in ASSET_TEMPLATES.items()
]))

def run_csrm(bundle, protocol=None, params=None, assets=None, seed=42, device="cpu", force_recompute=False):
    raise NotImplementedError(
        "CSRM adapter slot is registered, but the faithful CSRM implementation from the dedicated notebook "
        "should be pasted here before benchmark execution."
    )

# -------------------------------------------------------------------
# Faithful-ish EML adapter based on the uploaded EML notebook
# -------------------------------------------------------------------
from scipy import sparse as sp
from sklearn.preprocessing import MaxAbsScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVR

def _eml_safe_core_number(G):
    try:
        return nx.core_number(G)
    except Exception:
        H = G.copy()
        H.remove_edges_from(nx.selfloop_edges(H))
        return nx.core_number(H)

def _eml_estimate_beta_threshold(G):
    deg = np.array([d for _, d in G.degree()], dtype=float)
    if deg.size == 0 or np.mean(deg) == 0:
        return np.nan
    return float(np.mean(deg) / (np.mean(deg ** 2) - np.mean(deg) + 1e-12))

def _eml_neighbor_degree_dict(G):
    deg = dict(G.degree())
    return {str(v): float(sum(deg[u] for u in G.neighbors(v))) for v in G.nodes()}

def _eml_approximate_betweenness(G, k=200, seed=42):
    n = G.number_of_nodes()
    if n <= 200:
        return {str(k0): float(v0) for k0, v0 in nx.betweenness_centrality(G).items()}
    kk = min(k, max(10, n // 10))
    return {str(k0): float(v0) for k0, v0 in nx.betweenness_centrality(G, k=kk, seed=seed).items()}

def _eml_node_id_col(df):
    for c in ["node_id", "node", "Node", "id", "ID"]:
        if c in df.columns:
            return c
    raise ValueError("SIR dataframe must contain a node_id/node column.")

def _eml_choose_sample_size(n, train_ratio=0.1):
    if train_ratio is None:
        train_ratio = 0.1
    if train_ratio > 1:
        return max(3, min(n, int(train_ratio)))
    return max(3, min(n, int(np.ceil(train_ratio * n))))

def _eml_sample_uniform(nodes, sample_size, seed=42):
    rng = np.random.RandomState(seed)
    sample_size = min(sample_size, len(nodes))
    return sorted(rng.choice(len(nodes), size=sample_size, replace=False).tolist())

def _eml_sample_cluster(X, sample_size, seed=42):
    n = X.shape[0]
    if sample_size >= n:
        return list(range(n))
    n_clusters = min(max(2, int(np.sqrt(sample_size))), max(2, n))
    kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, batch_size=min(1024, n))
    labels = kmeans.fit_predict(X)
    chosen = []
    rng = np.random.RandomState(seed)
    per_cluster = max(1, sample_size // n_clusters)
    for c in range(n_clusters):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            continue
        take = min(len(idx), per_cluster)
        chosen.extend(rng.choice(idx, size=take, replace=False).tolist())
    if len(chosen) < sample_size:
        pool = sorted(set(range(n)) - set(chosen))
        extra = rng.choice(pool, size=min(len(pool), sample_size - len(chosen)), replace=False).tolist()
        chosen.extend(extra)
    return sorted(chosen[:sample_size])

def _eml_fit_svr(X_train, y_train, use_grid_search=True):
    scaler = MaxAbsScaler()
    Xs = scaler.fit_transform(X_train)

    if (len(y_train) < 8) or (np.unique(np.round(y_train, 12)).size < 3):
        model = SVR(kernel='rbf', C=10.0, gamma='scale', epsilon=0.01)
        model.fit(Xs, y_train)
        return model, scaler, {"fallback": True, "reason": "small_or_low_var_training_set"}

    if use_grid_search:
        param_grid = {
            'C': [1, 10, 100],
            'gamma': ['scale', 0.01, 0.1],
            'epsilon': [0.001, 0.01, 0.1],
            'kernel': ['rbf'],
        }
        cv = min(5, max(2, len(y_train) // 3))
        grid = GridSearchCV(
            SVR(),
            param_grid=param_grid,
            scoring='neg_mean_squared_error',
            cv=cv,
            n_jobs=-1,
        )
        grid.fit(Xs, y_train)
        return grid.best_estimator_, scaler, grid.best_params_

    model = SVR(kernel='rbf', C=10.0, gamma='scale', epsilon=0.01)
    model.fit(Xs, y_train)
    return model, scaler, {"fallback": False}

def _eml_predict_eml_scores(model, scaler, X_all, A_norm, eks_array, alpha_neighbor=0.6):
    Xs = scaler.transform(X_all)
    svr_scores = model.predict(Xs)
    neigh_term = A_norm.dot(eks_array).reshape(-1)
    eml_scores = svr_scores + alpha_neighbor * neigh_term
    return svr_scores, eml_scores

def _eml_build_feature_matrix(G, alpha1=0.1, alpha2=0.7, svd_dim_cap=64):
    nodes = [str(n) for n in G.nodes()]
    idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)

    rows, cols = [], []
    for u, v in G.edges():
        su, sv = str(u), str(v)
        i, j = idx[su], idx[sv]
        rows.extend([i, j])
        cols.extend([j, i])
    data = np.ones(len(rows), dtype=float)
    A = sp.csr_matrix((data, (rows, cols)), shape=(n, n))

    deg_arr = np.array(A.sum(axis=1)).reshape(-1)
    inv_deg = 1.0 / np.maximum(deg_arr, 1.0)
    A_norm = sp.diags(inv_deg).dot(A)

    svd_dim = max(2, min(svd_dim_cap, n - 1)) if n > 2 else 1
    scaler_adj = MaxAbsScaler()
    A_scaled = scaler_adj.fit_transform(A)
    if svd_dim >= 2:
        X_emb = TruncatedSVD(n_components=svd_dim, random_state=42).fit_transform(A_scaled)
    else:
        X_emb = deg_arr.reshape(-1, 1)

    degree = {str(k): float(v) for k, v in G.degree()}
    ks = {str(k): float(v) for k, v in _eml_safe_core_number(G).items()}
    nd = _eml_neighbor_degree_dict(G)

    deg_vec = np.array([degree[n] for n in nodes], dtype=float)
    ks_vec = np.array([ks[n] for n in nodes], dtype=float)
    nd_vec = np.array([nd[n] for n in nodes], dtype=float)
    eks_vec = alpha1 * deg_vec + alpha2 * ks_vec + (1.0 - alpha1 - alpha2) * nd_vec

    extra = np.vstack([deg_vec, ks_vec, nd_vec, eks_vec]).T
    X = np.hstack([X_emb, extra]).astype(np.float32)
    return X, A_norm, nodes, idx, degree, ks, eks_vec

def run_eml(bundle, protocol=None, params=None, assets=None, seed=42, device="cpu", force_recompute=False):
    validate_protocol(protocol, require_beta=True)
    params = params or {}

    beta = protocol["target_beta"]
    if bundle["sir_df"] is None or beta not in bundle["sir_df"].columns:
        raise ValueError(f"SIR beta column '{beta}' is not available")

    alpha1 = float(params.get("alpha1", 0.1))
    alpha2 = float(params.get("alpha2", 0.7))
    alpha_neighbor = float(params.get("alpha_neighbor", 0.6))
    train_ratio = params.get("train_ratio", protocol.get("train_ratio", 0.1))
    sampling_method = params.get("sampling_method", "cluster")
    use_grid_search = bool(params.get("use_grid_search", True))
    svd_dim_cap = int(params.get("svd_dim_cap", 64))

    t0 = time.time()
    G = bundle["graph_nx"]
    sir_df = bundle["sir_df"].copy()
    node_col = _eml_node_id_col(sir_df)
    sir_df[node_col] = sir_df[node_col].astype(str)

    X, A_norm, nodes, idx, degree, ks, eks_vec = _eml_build_feature_matrix(
        G, alpha1=alpha1, alpha2=alpha2, svd_dim_cap=svd_dim_cap
    )
    n = len(nodes)
    sample_size = _eml_choose_sample_size(n, train_ratio=train_ratio)

    if str(sampling_method).lower() == "uniform":
        sample_idx = _eml_sample_uniform(nodes, sample_size, seed=seed)
    else:
        sample_idx = _eml_sample_cluster(X, sample_size, seed=seed)

    gt = {str(r[node_col]): safe_float(r[beta]) for _, r in sir_df[[node_col, beta]].dropna().iterrows()}
    common_train_nodes = [nodes[i] for i in sample_idx if nodes[i] in gt]
    if len(common_train_nodes) < 3:
        raise ValueError(f"Too few labeled train nodes for EML at beta={beta}: {len(common_train_nodes)}")

    train_mask = np.array([idx[n0] for n0 in common_train_nodes], dtype=int)
    y_train = np.array([gt[n0] for n0 in common_train_nodes], dtype=float)
    X_train = X[train_mask]

    fit_t0 = time.time()
    model, scaler, best_params = _eml_fit_svr(X_train, y_train, use_grid_search=use_grid_search)
    fit_time = time.time() - fit_t0

    infer_t0 = time.time()
    _, eml_scores = _eml_predict_eml_scores(model, scaler, X, A_norm, eks_vec, alpha_neighbor=alpha_neighbor)
    infer_time = time.time() - infer_t0

    score_dict = {node: float(score) for node, score in zip(nodes, eml_scores)}
    meta = {
        "protocol": protocol.get("mode", "supervised_rank"),
        "target_beta": beta,
        "n_train": int(len(common_train_nodes)),
        "train_ratio": float(train_ratio) if train_ratio is not None else None,
        "sampling_method": sampling_method,
        "best_params": best_params,
        "beta_th_est": _eml_estimate_beta_threshold(G),
        "fit_time_sec": fit_time,
        "infer_time_sec": infer_time,
        "total_time_sec": time.time() - t0,
        "alpha1": alpha1,
        "alpha2": alpha2,
        "alpha_neighbor": alpha_neighbor,
    }
    return package_result("eml", "feature_ml", bundle, score_dict, node_order=nodes, meta=meta)

# -------------------------------------------------------------------
# Graph-learning methods:
# the faithful per-node adapters are still notebook-specific because
# they require method-owned assets / training graphs / caches.
# We therefore keep runtime adapters explicit and use external-import
# helpers later in the notebook to merge their already-computed results.
# -------------------------------------------------------------------
def run_agnn(bundle, protocol=None, params=None, assets=None, seed=42, device="cpu", force_recompute=False):
    raise NotImplementedError(
        "AGNN is handled through the external-results bridge in this notebook. "
        "Run the dedicated AGNN notebook first, then import its saved results workbook."
    )

def run_mrcnn(bundle, protocol=None, params=None, assets=None, seed=42, device="cpu", force_recompute=False):
    raise NotImplementedError(
        "M-RCNN is handled through the external-results bridge in this notebook. "
        "Run the dedicated M-RCNN notebook first, then import its saved results workbook."
    )

def run_cnini(bundle, protocol=None, params=None, assets=None, seed=42, device="cpu", force_recompute=False):
    raise NotImplementedError(
        "CNINI is handled through the external-results bridge in this notebook. "
        "Run the dedicated CNINI notebook first, then import its saved results workbook."
    )

METHOD_REGISTRY_V2 = {
    "dc":    {"family": "structural", "runner": run_dc,    "needs_protocol": False, "needs_assets": False, "status": "ready"},
    "h":     {"family": "structural", "runner": run_h,     "needs_protocol": False, "needs_assets": False, "status": "ready"},
    "nd":    {"family": "structural", "runner": run_nd,    "needs_protocol": False, "needs_assets": False, "status": "ready"},
    "slc":   {"family": "structural", "runner": run_slc,   "needs_protocol": False, "needs_assets": False, "status": "ready"},
    "laspn": {"family": "structural", "runner": run_laspn, "needs_protocol": False, "needs_assets": False, "status": "ready"},

    "bc":    {"family": "structural", "runner": run_bc,    "needs_protocol": False, "needs_assets": False, "status": "ready"},
    "cc":    {"family": "structural", "runner": run_cc,    "needs_protocol": False, "needs_assets": False, "status": "ready"},
    "pr":    {"family": "structural", "runner": run_pr,    "needs_protocol": False, "needs_assets": False, "status": "ready"},

    "ks":    {"family": "structural", "runner": run_ks,    "needs_protocol": False, "needs_assets": False, "status": "ready"},
    "csrm":  {"family": "structural", "runner": run_csrm,  "needs_protocol": False, "needs_assets": False, "status": "scaffold"},
    "cagm":  {"family": "structural", "runner": run_cagm_fixed, "needs_protocol": False, "needs_assets": False, "status": "ready"},
    "dkbc":  {"family": "structural", "runner": run_dkbc,  "needs_protocol": False, "needs_assets": False, "status": "ready"},
    "glc":   {"family": "structural", "runner": run_glc,   "needs_protocol": False, "needs_assets": False, "status": "ready"},
    "mv":    {"family": "structural", "runner": run_mv,    "needs_protocol": False, "needs_assets": False, "status": "ready"},
    "mdc":   {"family": "structural", "runner": run_mdc,   "needs_protocol": False, "needs_assets": False, "status": "ready"},

    "eml":   {"family": "feature_ml", "runner": run_eml,   "needs_protocol": True,  "needs_assets": False, "status": "ready"},
    "agnn":  {"family": "graph_learning", "runner": run_agnn,  "needs_protocol": True, "needs_assets": True, "status": "callable_child_notebook"},
    "mrcnn": {"family": "graph_learning", "runner": run_mrcnn, "needs_protocol": True, "needs_assets": True, "status": "callable_child_notebook"},
    "cnini": {"family": "graph_learning", "runner": run_cnini, "needs_protocol": True, "needs_assets": True, "status": "callable_child_notebook"},
}

def registry_status_df():
    rows = []
    for k, v in METHOD_REGISTRY_V2.items():
        rows.append({
            "method_id": k,
            "family": v["family"],
            "needs_protocol": v["needs_protocol"],
            "needs_assets": v["needs_assets"],
            "status": v["status"],
        })
    return pd.DataFrame(rows).sort_values(["family", "method_id"]).reset_index(drop=True)

display(registry_status_df())


def execute_one_method_v2(
    bundle,
    method_id,
    protocol=None,
    params=None,
    assets=None,
    seed=42,
    device="cpu",
    force_recompute=False,
):
    if method_id not in METHOD_REGISTRY_V2:
        raise KeyError(f"Unknown method_id: {method_id}")

    spec = METHOD_REGISTRY_V2[method_id]
    runner = spec["runner"]

    if spec["needs_protocol"] and protocol is None:
        raise ValueError(f"{method_id} requires protocol")
    if spec["needs_assets"] and assets is None:
        assets = prepare_method_asset_dirs(method_id, assets)

    if not spec["needs_protocol"] and not spec["needs_assets"]:
        return runner(bundle, params=params, seed=seed)

    kwargs = {
        "bundle": bundle,
        "protocol": protocol,
        "params": params,
        "assets": assets,
        "seed": seed,
        "device": device,
        "force_recompute": force_recompute,
    }
    return runner(**kwargs)


# Quick structural smoke test
# This cell remains lightweight and uses only methods that are already executable here.

# sample_files = discover_excel_datasets(DATASET_DIR)
# if sample_files:
#     bundle = load_excel_dataset(sample_files[0])
#     for mid in ["dc", "h", "nd", "slc", "ks", "glc", "cagm", "dkbc", "mv", "mdc"]:
#         out = execute_one_method_v2(bundle, mid)
#         print(mid, len(out["scores"]), list(out["scores"].items())[:3])

# بارگذاری کتابخانه مشترک بنچمارک
# این فایل باید کنار نوت‌بوک فعلی باشد
# Jupyter-only: %run benchmark_shared.ipynb

# توابع بارگذاری نتایج از دیسک

def _load_precomputed(method_id, bundle, default_protocol):
    """
    امتیازهای از پیش محاسبه‌شده را از دیسک می‌خواند.
    اگر فایل پیدا نشد، خطای واضح می‌دهد.
    """
    dataset = bundle["dataset_name"]

    try:
        scores = load_scores(dataset, method_id, default_protocol)
    except FileNotFoundError:
        raise RuntimeError(
            f"نتایج {method_id} برای دیتاست '{dataset}' پیدا نشد. "
            f"ابتدا نوت‌بوک {method_id} را اجرا کنید. "
            f"مسیر مورد انتظار: {RESULTS_ROOT}/scores/{dataset}/{method_id}/{default_protocol}/"
        )

    try:
        src_meta = load_meta(dataset, method_id, default_protocol)
    except Exception:
        src_meta = {}

    meta = {
        "protocol": default_protocol,
        "adapter_type": "precomputed_loader",
        "total_time_sec": src_meta.get("total_time_sec", 0.0),
    }
    return {
        "method": method_id,
        "scores": scores,
        "meta": meta,
    }


def run_agnn(bundle, protocol=None, params=None, assets=None,
             seed=42, device="cpu", force_recompute=False):
    return _load_precomputed("agnn", bundle, "half_transfer")


def run_mrcnn(bundle, protocol=None, params=None, assets=None,
              seed=42, device="cpu", force_recompute=False):
    return _load_precomputed("mrcnn", bundle, "transfer")


def run_cnini(bundle, protocol=None, params=None, assets=None,
              seed=42, device="cpu", force_recompute=False):
    return _load_precomputed("cnini", bundle, "transfer")


print("توابع بارگذاری تعریف شدند: run_agnn, run_mrcnn, run_cnini")

# به‌روزرسانی رجیستری — جایگزینی توابع قبلی با بارگذارها

if "METHOD_REGISTRY_V2" in dir():
    for _mid in ("agnn", "mrcnn", "cnini"):
        if _mid in METHOD_REGISTRY_V2:
            METHOD_REGISTRY_V2[_mid]["runner"] = globals()[f"run_{_mid}"]
            METHOD_REGISTRY_V2[_mid]["status"] = "ready_via_loader"
            METHOD_REGISTRY_V2[_mid]["needs_protocol"] = False
            METHOD_REGISTRY_V2[_mid]["needs_assets"] = False

    # حذف سی‌اس‌آرام از رجیستری (هنوز پیاده‌سازی نشده)
    if "csrm" in METHOD_REGISTRY_V2:
        del METHOD_REGISTRY_V2["csrm"]
        print("سی‌اس‌آرام از رجیستری حذف شد (پیاده‌سازی نشده)")

    print()
    print("وضعیت رجیستری:")
    display(registry_status_df())
else:
    print("هشدار: این سلول باید داخل اسکافولد اجرا شود.")

# بررسی: کدام نتایج یادگیری موجود هستند؟

expected = {
    "eml": "in_dataset",
    "mrcnn": "transfer",
    "agnn": "half_transfer",
    "cnini": "transfer",
}

try:
    dataset_files = discover_excel_datasets(DATASET_DIR)
    dataset_names = [p.stem for p in dataset_files]
except Exception:
    dataset_names = []
    print("هشدار: دیتاست‌ها پیدا نشدند. DATASET_DIR را بررسی کنید.")

if dataset_names:
    rows = []
    for ds in dataset_names:
        for m, proto in expected.items():
            path = RESULTS_ROOT / "scores" / ds / m / proto / "scores.csv"
            rows.append({"dataset": ds, "method": m, "protocol": proto,
                         "available": path.exists()})

    check_df = pd.DataFrame(rows)
    pivot = check_df.pivot_table(index="dataset", columns="method",
                                values="available", aggfunc="first")
    display(pivot.replace({True: "✓", False: "—"}))

    missing = check_df[~check_df["available"]]
    if not missing.empty:
        print(f"\n{len(missing)} نتیجه هنوز موجود نیست.")
        print("نوت‌بوک‌های یادگیری مربوطه را اجرا کنید.")
    else:
        print("\nهمه نتایج موجود هستند. آماده اجرای بنچمارک کامل.")

# اجرای همه روش‌ها روی همه دیتاست‌ها
# سلول‌های زیر را فقط وقتی اجرا کنید که بررسی بالا همه تیک‌ها را نشان داده باشد.

# full_metrics = run_all_datasets(
#     dataset_dir=DATASET_DIR,
#     method_ids=None,   # همه روش‌ها
#     seed=42,
#     device="cpu",
# )
# display(aggregate_main_results(full_metrics))


# ============================================================
# PATCH: fast LASPN + flexible learning readers + cagm alias
# ============================================================
import math, time
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import kendalltau, spearmanr

# ---------- 1) Faster LASPN / WSLC override ----------

def _wslc_weight_pair_fast(du, dv):
    denom = du + dv
    return 0.0 if denom == 0 else (2.0 * du * dv) / denom


def _wslc_semi_local_fast(G, source, deg_map, lengths, L=2):
    du = deg_map[source]
    acc, cnt = 0.0, 0
    for v, dist in lengths.items():
        if v == source or dist < 1 or dist > L:
            continue
        dv = deg_map[v]
        a = _wslc_weight_pair_fast(du, dv)
        denom = (du + dv) * dist
        if denom > 0 and a > 0:
            acc += math.sqrt(a * du) / denom
        cnt += 1
    return 0.0 if cnt == 0 else acc / cnt


def _wslc_avg_shortest_path_sample(G_sub, sample_cap=32, seed=42):
    n = G_sub.number_of_nodes()
    if n <= 1:
        return 0.0
    nodes = list(G_sub.nodes())
    rng = np.random.default_rng(seed)
    if n <= sample_cap:
        sample_nodes = nodes
    else:
        idx = rng.choice(n, size=sample_cap, replace=False)
        sample_nodes = [nodes[i] for i in idx]
    total, pairs = 0.0, 0
    for s in sample_nodes:
        dist = nx.single_source_shortest_path_length(G_sub, s)
        for t in sample_nodes:
            if s == t:
                continue
            if t in dist:
                total += dist[t]
                pairs += 1
    return 0.0 if pairs == 0 else total / pairs


def compute_laspn_fast_scalable(G, L=2, sample_cap=32, seed=42, verbose=False):
    nodes = list(G.nodes())
    n = len(nodes)
    deg_map = {v: float(G.degree(v)) for v in nodes}
    scores = {}
    for i, source in enumerate(nodes, 1):
        lengths = nx.single_source_shortest_path_length(G, source, cutoff=L)
        q_local = deg_map[source] / max(1, n)
        q_semi = _wslc_semi_local_fast(G, source, deg_map, lengths, L=L)
        local_nodes = list(lengths.keys())
        if len(local_nodes) <= 2:
            q_lrasp = 0.0
        else:
            G_sub = G.subgraph(local_nodes).copy()
            base_asp = _wslc_avg_shortest_path_sample(G_sub, sample_cap=sample_cap, seed=seed)
            if base_asp == 0 or source not in G_sub:
                q_lrasp = 0.0
            else:
                G_removed = G_sub.copy()
                G_removed.remove_node(source)
                asp_removed = _wslc_avg_shortest_path_sample(G_removed, sample_cap=sample_cap, seed=seed) if G_removed.number_of_nodes() > 1 else 0.0
                q_lrasp = abs(asp_removed - base_asp) / base_asp if base_asp != 0 else 0.0
        sc = q_lrasp / (q_local + q_lrasp) if (q_local + q_lrasp) > 0 else 0.0
        scores[str(source)] = float(sc * q_local + (1.0 - sc) * q_semi)
        if verbose and (i == 1 or i % max(1, n // 10) == 0 or i == n):
            print(f"  progress {i}/{n}")
    return scores


def run_laspn(bundle, *, params=None, seed=42):
    t0 = time.time()
    G = bundle["graph_nx"]
    N = G.number_of_nodes()
    cfg = {"L": 2 if N > 1000 else 3, "sample_cap": 16 if N > 3000 else 32}
    if params:
        cfg.update(params)
    score_dict = compute_laspn_fast_scalable(
        G,
        L=int(cfg.get("L", 2)),
        sample_cap=int(cfg.get("sample_cap", 32)),
        seed=seed,
        verbose=False,
    )
    return finalize_result(
        "laspn", "neighborhood", score_dict, bundle["node_list"], t0,
        params={"L": int(cfg.get("L", 2)), "sample_cap": int(cfg.get("sample_cap", 32)), "implementation": "laspn_fast_scalable"},
    )

if "METHODS_REGISTRY" in globals() and "laspn" in METHODS_REGISTRY:
    METHODS_REGISTRY["laspn"]["runner"] = run_laspn
if "METHOD_REGISTRY_V2" in globals() and "laspn" in METHOD_REGISTRY_V2:
    METHOD_REGISTRY_V2["laspn"]["runner"] = run_laspn

# optional alias for cagm if benchmark list uses cagm instead of cagm_fixed
if "METHODS_REGISTRY" in globals() and "cagm" not in METHODS_REGISTRY and "cagm_fixed" in METHODS_REGISTRY:
    METHODS_REGISTRY["cagm"] = METHODS_REGISTRY["cagm_fixed"]
if "METHOD_REGISTRY_V2" in globals() and "cagm" not in METHOD_REGISTRY_V2 and "cagm_fixed" in METHOD_REGISTRY_V2:
    METHOD_REGISTRY_V2["cagm"] = METHOD_REGISTRY_V2["cagm_fixed"]

# ---------- 2) Flexible learning-result reader ----------

def _compute_tau_rows_from_score_df(score_df, method_id, score_col, dataset_dir):
    rows = []
    score_df = score_df.copy()
    score_df["dataset"] = score_df["dataset"].astype(str)
    score_df["node_id"] = score_df["node_id"].astype(str)
    for dataset_name, sdf in score_df.groupby("dataset"):
        dataset_path = Path(dataset_dir) / f"{dataset_name}.xlsx"
        if not dataset_path.exists():
            alt = Path(dataset_dir) / dataset_name
            dataset_path = alt if alt.exists() else dataset_path
        if not dataset_path.exists():
            print(f"dataset file not found for {method_id}: {dataset_name}")
            continue
        try:
            bundle = load_excel_dataset(dataset_path)
        except Exception as e:
            print(f"failed to load dataset for {method_id} / {dataset_name}: {e}")
            continue
        sir_df = bundle.get("sir_df", pd.DataFrame()).copy()
        if sir_df is None or sir_df.empty:
            continue
        node_col = None
        for c in ["node", "Node", "node_id", "id"]:
            if c in sir_df.columns:
                node_col = c
                break
        if node_col is None:
            continue
        sir_df[node_col] = sir_df[node_col].astype(str)
        merged = sir_df.merge(sdf[["node_id", score_col]], left_on=node_col, right_on="node_id", how="inner")
        beta_cols = [c for c in sir_df.columns if str(c).startswith("Beta_")]
        for beta_col in beta_cols:
            temp = merged[[score_col, beta_col]].dropna()
            if len(temp) < 2:
                tau = np.nan
                rho = np.nan
                n_common = len(temp)
            else:
                tau = kendalltau(temp[score_col], temp[beta_col]).correlation
                rho = spearmanr(temp[score_col], temp[beta_col]).correlation
                n_common = len(temp)
            rows.append({
                "dataset": dataset_name,
                "method": method_id,
                "family": "learning",
                "protocol": "transfer",
                "beta": beta_col,
                "seed": 42,
                "tau": tau,
                "rho": rho,
                "n_common": int(n_common),
                "n_nodes_graph": int(bundle["graph_nx"].number_of_nodes()),
                "n_edges_graph": int(bundle["graph_nx"].number_of_edges()),
            })
    return pd.DataFrame(rows)


def read_learning_results_xlsx(path, method_id, tau_col=None):
    if not path.exists():
        print(f'فایل پیدا نشد: {path}')
        return pd.DataFrame()
    try:
        df = pd.read_excel(path)
    except Exception:
        df = pd.read_excel(path, sheet_name=0)

    if tau_col is not None and tau_col in df.columns:
        rows = []
        for _, r in df.iterrows():
            rows.append({
                'dataset': str(r.get('dataset', '')),
                'method': method_id,
                'family': 'learning',
                'protocol': 'transfer',
                'beta': str(r.get('beta_col', r.get('beta', ''))),
                'seed': 42,
                'tau': float(r[tau_col]) if pd.notna(r[tau_col]) else np.nan,
                'rho': float(r.get('spearman_rho', r.get('rho', np.nan))) if pd.notna(r.get('spearman_rho', r.get('rho', np.nan))) else np.nan,
                'n_common': int(r.get('n_common', 0)) if pd.notna(r.get('n_common', np.nan)) else 0,
                'n_nodes_graph': int(r.get('n_nodes_graph', r.get('n_nodes', 0))) if pd.notna(r.get('n_nodes_graph', r.get('n_nodes', np.nan))) else 0,
                'n_edges_graph': int(r.get('n_edges_graph', r.get('n_edges', 0))) if pd.notna(r.get('n_edges_graph', r.get('n_edges', np.nan))) else 0,
            })
        return pd.DataFrame(rows)

    score_col_candidates = {
        'agnn': ['agnn_score'],
        'cnini': ['cnini_score'],
        'eml': ['eml_score', 'prediction', 'score'],
    }.get(method_id, [])
    for score_col in score_col_candidates:
        if score_col in df.columns and 'dataset' in df.columns and 'node_id' in df.columns:
            print(f'{method_id}: score-level file detected, converting scores to per-beta tau metrics using dataset SIR labels...')
            return _compute_tau_rows_from_score_df(df, method_id, score_col, DATASET_DIR)

    print(f'ستون مناسب برای {method_id} در فایل {path.name} پیدا نشد')
    print(f'  ستون‌های موجود: {list(df.columns)}')
    return pd.DataFrame()

print('Patch active: fast LASPN + flexible AGNN/CNINI/EML readers + cagm alias')

from pathlib import Path
import shutil

# مسیر پوشه‌ای که می‌خواهی zip شود
src_dir = Path("results/unified_benchmark_final")

# مسیر فایل zip خروجی
zip_base = src_dir.parent / src_dir.name
zip_path = Path(str(zip_base) + ".zip")

if not src_dir.exists():
    raise FileNotFoundError(f"Folder not found: {src_dir}")

# اگر قبلاً zip وجود دارد، حذفش کن
if zip_path.exists():
    zip_path.unlink()

# ساخت zip
shutil.make_archive(
    base_name=str(zip_base),
    format="zip",
    root_dir=str(src_dir.parent),
    base_dir=src_dir.name
)

print("ZIP created successfully:")
print(zip_path)
print(f"Size: {zip_path.stat().st_size / (1024*1024):.2f} MB")

from pathlib import Path
import shutil

# مسیر پوشه‌ای که می‌خواهی zip شود
src_dir = Path("results/eml_outputs")

# مسیر فایل zip خروجی
zip_base = src_dir.parent / src_dir.name
zip_path = Path(str(zip_base) + ".zip")

if not src_dir.exists():
    raise FileNotFoundError(f"Folder not found: {src_dir}")

# اگر قبلاً zip وجود دارد، حذفش کن
if zip_path.exists():
    zip_path.unlink()

# ساخت zip
shutil.make_archive(
    base_name=str(zip_base),
    format="zip",
    root_dir=str(src_dir.parent),
    base_dir=src_dir.name
)

print("ZIP created successfully:")
print(zip_path)
print(f"Size: {zip_path.stat().st_size / (1024*1024):.2f} MB")

