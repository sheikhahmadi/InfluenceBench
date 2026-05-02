# Jupyter-only: !pip install openpyxl


import os
import math
import warnings
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import networkx as nx

from scipy.stats import kendalltau

warnings.filterwarnings("ignore")

DATA_DIR = "datasets"
RESULT_DIR = "results_csrm"
os.makedirs(RESULT_DIR, exist_ok=True)

# Beta columns in our Excel files are named Beta_0, Beta_1, ...
# If you want to show the original real beta values in reports, use this map.
DEFAULT_BETA_VALUES = [0.01, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]

print("Current working directory:", os.getcwd())
print("DATA_DIR exists?", os.path.isdir(DATA_DIR))
if os.path.isdir(DATA_DIR):
    print("Excel files found:")
    for f in sorted(os.listdir(DATA_DIR)):
        if f.lower().endswith(".xlsx"):
            print(" -", f)


def find_sir_sheet(xls):
    for s in xls.sheet_names:
        if s.strip().lower() == "sir":
            return s
    for s in xls.sheet_names:
        if "sir" in s.strip().lower():
            return s
    raise ValueError("No SIR sheet found.")

def find_edge_sheet(xls):
    # Prefer explicit names first
    preferred = ["edges", "edge", "edgelist", "links", "network"]
    lower_map = {s.lower().strip(): s for s in xls.sheet_names}
    for p in preferred:
        if p in lower_map:
            return lower_map[p]
    # Otherwise choose the first non-SIR sheet
    sir_sheet = find_sir_sheet(xls)
    for s in xls.sheet_names:
        if s != sir_sheet:
            return s
    raise ValueError("No edge-list sheet found.")

def _clean_edge_dataframe(df_edges):
    # Keep first two columns only
    df_edges = df_edges.dropna(how="all")
    if df_edges.shape[1] < 2:
        raise ValueError("Edge sheet has fewer than 2 columns.")

    src_col, dst_col = df_edges.columns[:2]
    df_edges = df_edges[[src_col, dst_col]].copy()
    df_edges.columns = ["src", "dst"]

    # Remove obvious comment / malformed rows such as '#'
    df_edges["src"] = pd.to_numeric(df_edges["src"], errors="coerce")
    df_edges["dst"] = pd.to_numeric(df_edges["dst"], errors="coerce")
    df_edges = df_edges.dropna(subset=["src", "dst"]).copy()

    # Cast after cleaning
    df_edges["src"] = df_edges["src"].astype(int)
    df_edges["dst"] = df_edges["dst"].astype(int)

    # Remove self-loops and duplicates
    df_edges = df_edges[df_edges["src"] != df_edges["dst"]].drop_duplicates()
    return df_edges

def load_excel_graph_dataset(filepath):
    xls = pd.ExcelFile(filepath)
    sir_sheet = find_sir_sheet(xls)
    edge_sheet = find_edge_sheet(xls)

    # Read the edge sheet normally first; if it is malformed, fallback to header=None
    try:
        df_edges = pd.read_excel(filepath, sheet_name=edge_sheet)
        df_edges = _clean_edge_dataframe(df_edges)
    except Exception:
        df_edges = pd.read_excel(filepath, sheet_name=edge_sheet, header=None)
        df_edges = _clean_edge_dataframe(df_edges)

    df_sir = pd.read_excel(filepath, sheet_name=sir_sheet)

    # SIR dataframe
    df_sir = df_sir.dropna(how="all")
    node_col = df_sir.columns[0]
    beta_cols = [c for c in df_sir.columns if str(c).startswith("Beta_")]

    if not beta_cols:
        raise ValueError("No Beta_* columns found in SIR sheet.")

    # Build graph
    G = nx.Graph()
    G.add_edges_from(df_edges[["src", "dst"]].itertuples(index=False, name=None))

    # Add isolated nodes if they appear in SIR
    sir_nodes = pd.to_numeric(df_sir[node_col], errors="coerce").dropna().astype(int).tolist()
    G.add_nodes_from(sir_nodes)

    # Keep only one row per node in SIR
    df_sir = df_sir[[node_col] + beta_cols].copy()
    df_sir[node_col] = pd.to_numeric(df_sir[node_col], errors="coerce")
    df_sir = df_sir.dropna(subset=[node_col]).drop_duplicates(subset=[node_col])
    df_sir[node_col] = df_sir[node_col].astype(int)

    return {
        "G": G,
        "sir_df": df_sir,
        "node_col": node_col,
        "beta_cols": beta_cols,
        "sir_sheet": sir_sheet,
        "edge_sheet": edge_sheet,
    }

def list_dataset_files(data_dir=DATA_DIR):
    if not os.path.isdir(data_dir):
        return []
    return sorted(
        os.path.join(data_dir, f)
        for f in os.listdir(data_dir)
        if f.lower().endswith(".xlsx")
    )


def safe_kendalltau(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 2:
        return np.nan
    tau, _ = kendalltau(x[mask], y[mask])
    return float(tau) if tau is not None else np.nan

def h_index_of_list(values):
    vals = sorted([int(v) for v in values if v is not None], reverse=True)
    h = 0
    for i, v in enumerate(vals, start=1):
        if v >= i:
            h = i
        else:
            break
    return h

def node_h_index(G):
    deg = dict(G.degree())
    out = {}
    for n in G.nodes():
        neigh_deg = [deg[v] for v in G.neighbors(n)]
        out[n] = h_index_of_list(neigh_deg)
    return out

def monotonicity(scores):
    # Common uniqueness / monotonicity style measure
    vals = list(scores.values()) if isinstance(scores, dict) else list(scores)
    n = len(vals)
    if n <= 1:
        return np.nan
    counts = Counter(vals)
    tie_term = sum(c * (c - 1) for c in counts.values())
    return (1.0 - tie_term / (n * (n - 1))) ** 2

def topk_jaccard(scores_a, scores_b, frac=0.05):
    # Higher scores = better
    if isinstance(scores_a, dict):
        items_a = sorted(scores_a.items(), key=lambda x: (-x[1], x[0]))
        items_b = sorted(scores_b.items(), key=lambda x: (-x[1], x[0]))
        n = min(len(items_a), len(items_b))
        k = max(1, int(math.ceil(frac * n)))
        set_a = {n for n, _ in items_a[:k]}
        set_b = {n for n, _ in items_b[:k]}
    else:
        raise ValueError("topk_jaccard expects dict scores.")
    denom = len(set_a | set_b)
    return len(set_a & set_b) / denom if denom else np.nan

def beta_display_map(beta_cols):
    vals = DEFAULT_BETA_VALUES[:len(beta_cols)]
    return {c: vals[i] if i < len(vals) else None for i, c in enumerate(beta_cols)}


def kshell_hierarchy_trace(G):
    '''
    Reconstruct a peeling trace that provides, for each node:
      - ks  : shell index
      - HI  : hierarchy / iteration index
      - rem_neighbors : neighbors still present right before node removal
      - rem_subgraph_nodes : alive nodes right before node removal (optional)
    '''
    H = G.copy()
    ks = {}
    HI = {}
    rem_neighbors = {}
    removal_order = {}
    step = 0

    while H.number_of_nodes() > 0:
        current_k = min(dict(H.degree()).values()) if H.number_of_nodes() > 0 else 0

        while True:
            deg_dict = dict(H.degree())
            peel = sorted([n for n, d in deg_dict.items() if d <= current_k])
            if not peel:
                break

            # Record state before removing this batch
            alive_nodes = set(H.nodes())
            for n in peel:
                step += 1
                ks[n] = int(current_k)
                HI[n] = int(step)
                rem_neighbors[n] = sorted([v for v in H.neighbors(n) if v in alive_nodes and v != n])
                removal_order[n] = step

            H.remove_nodes_from(peel)

            if H.number_of_nodes() == 0:
                break

        # Continue outer loop on the reduced graph

    return {
        "ks": ks,
        "HI": HI,
        "rem_neighbors": rem_neighbors,
        "removal_order": removal_order,
    }

def remaining_local_clustering(rem_neighbors_map):
    cR = {}
    for n, neighs in rem_neighbors_map.items():
        kR = len(neighs)
        if kR < 2:
            cR[n] = 0.0
            continue
        # Build induced subgraph among neighbors only
        # We do not need the full graph here yet; triangles are edge counts inside the neighbor-induced subgraph
        cR[n] = None
    return cR

def compute_cR_from_graph(G, rem_neighbors_map):
    cR = {}
    for n, neighs in rem_neighbors_map.items():
        kR = len(neighs)
        if kR < 2:
            cR[n] = 0.0
            continue
        SG = G.subgraph(neighs)
        # Eq. (18) is the standard local clustering form inside the remaining-neighbor subgraph
        # c_i^R = 2|T_i^R| / (k_i^R (k_i^R - 1))
        num_edges = SG.number_of_edges()
        cR[n] = 2.0 * num_edges / (kR * (kR - 1))
    return cR

def compute_structure_shell_vectors(G, ks, HI, rem_neighbors, cR):
    hi_max = max(HI.values()) if HI else 0
    ssv = {}

    for i in G.nodes():
        vec = np.zeros(hi_max, dtype=float)
        neighs = rem_neighbors.get(i, [])
        if not neighs:
            ssv[i] = vec
            continue

        # Count remaining neighbors by their hierarchy index
        by_hi = Counter(HI[j] for j in neighs if j in HI)

        for x in range(1, hi_max + 1):
            s_j = by_hi.get(x, 0)
            if s_j == 0:
                vec[x - 1] = 0.0
            else:
                # Paper Eq. (14): two-part treatment based on hierarchy relation
                # We use the paper-consistent interpretation:
                #   if HI_i > x  -> count only
                #   else         -> count * (1 + c_i^R)
                if HI[i] > x:
                    vec[x - 1] = float(s_j)
                else:
                    vec[x - 1] = float(s_j) * (1.0 + cR[i])

        ssv[i] = vec

    return ssv

def centered_cosine_similarity(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size == 0 or b.size == 0:
        return 0.0
    a0 = a - a.mean()
    b0 = b - b.mean()
    na = np.linalg.norm(a0)
    nb = np.linalg.norm(b0)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a0, b0) / (na * nb))

def compute_csrm(G):
    trace = kshell_hierarchy_trace(G)
    ks = trace["ks"]
    HI = trace["HI"]
    rem_neighbors = trace["rem_neighbors"]

    cR = compute_cR_from_graph(G, rem_neighbors)
    ssv = compute_structure_shell_vectors(G, ks, HI, rem_neighbors, cR)

    n = G.number_of_nodes()
    m = G.number_of_edges()
    scale_nm = (1.0 + n / m) if m > 0 else 1.0

    # Structural iteration factor (paper Eq. 17 + Algorithm 1)
    d = {}
    for i in G.nodes():
        neighs = rem_neighbors.get(i, [])
        if not neighs:
            d[i] = float(ks[i] * scale_nm)
            continue

        ks_max_R = max(ks[j] for j in neighs) if neighs else 0.0

        u = 0.0
        s = 0.0
        for j in neighs:
            cs_ij = centered_cosine_similarity(ssv[i], ssv[j])
            u += ks[j] * (2.0 - cs_ij) / (1.0 + cR[i])
            s += 3.0 * ks_max_R

        ratio = (u / s) if s > 0 else 0.0
        d[i] = float(ks[i] * scale_nm * (1.0 + ratio))

    # Cumulative CSRM (paper Eq. 19)
    csrm = {}
    for i in G.nodes():
        total = d[i]
        for j in G.neighbors(i):
            total += d.get(j, 0.0)
        csrm[i] = float(total)

    aux = {
        "ks": ks,
        "HI": HI,
        "cR": cR,
        "d": d,
        "ssv": ssv,
        "trace": trace,
    }
    return csrm, aux


def compute_baselines(G):
    degree = dict(G.degree())
    kshell = nx.core_number(G) if G.number_of_nodes() > 0 else {}
    hindex = node_h_index(G)
    pagerank = nx.pagerank(G) if G.number_of_nodes() > 0 and G.number_of_edges() > 0 else {n: 0.0 for n in G.nodes()}
    betweenness = nx.betweenness_centrality(G, normalized=True) if G.number_of_nodes() > 1 else {n: 0.0 for n in G.nodes()}

    return {
        "CSRM": None,  # filled later
        "Degree": degree,
        "KShell": kshell,
        "HIndex": hindex,
        "PageRank": pagerank,
        "Betweenness": betweenness,
    }


def evaluate_one_dataset(filepath):
    name = os.path.splitext(os.path.basename(filepath))[0]
    data = load_excel_graph_dataset(filepath)

    G = data["G"]
    sir_df = data["sir_df"].copy()
    node_col = data["node_col"]
    beta_cols = data["beta_cols"]
    beta_map = beta_display_map(beta_cols)

    # Compute methods
    csrm_scores, aux = compute_csrm(G)
    methods = compute_baselines(G)
    methods["CSRM"] = csrm_scores

    # Align SIR and method scores on common nodes
    nodes = sorted(set(G.nodes()) & set(sir_df[node_col].tolist()))
    sir_df = sir_df[sir_df[node_col].isin(nodes)].copy().sort_values(node_col)

    results = []
    jaccard_results = []

    for beta_col in beta_cols:
        sir_scores = dict(zip(sir_df[node_col], sir_df[beta_col]))

        row = {
            "dataset": name,
            "n_nodes": G.number_of_nodes(),
            "n_edges": G.number_of_edges(),
            "beta_col": beta_col,
            "beta_value": beta_map.get(beta_col, np.nan),
        }

        for method_name, score_dict in methods.items():
            aligned_method = np.array([score_dict.get(n, np.nan) for n in sir_df[node_col]], dtype=float)
            aligned_sir = np.array([sir_scores.get(n, np.nan) for n in sir_df[node_col]], dtype=float)
            row[f"{method_name}_tau"] = safe_kendalltau(aligned_method, aligned_sir)

            # Top-k Jaccard at a few practical cutoffs
            for frac in (0.01, 0.05, 0.10):
                j = topk_jaccard(score_dict, sir_scores, frac=frac)
                jaccard_results.append({
                    "dataset": name,
                    "beta_col": beta_col,
                    "beta_value": beta_map.get(beta_col, np.nan),
                    "method": method_name,
                    "top_frac": frac,
                    "jaccard": j
                })

        results.append(row)

    results_df = pd.DataFrame(results)
    jaccard_df = pd.DataFrame(jaccard_results)

    mono = {method_name: monotonicity(score_dict) for method_name, score_dict in methods.items()}

    summary_row = {
        "dataset": name,
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "n_betas": len(beta_cols),
    }
    for method_name in methods:
        tau_col = f"{method_name}_tau"
        summary_row[f"{method_name}_mean"] = results_df[tau_col].mean()
        summary_row[f"{method_name}_std"] = results_df[tau_col].std(ddof=0)
        summary_row[f"{method_name}_mono"] = mono[method_name]

    return {
        "name": name,
        "graph": G,
        "results_df": results_df,
        "summary_row": summary_row,
        "jaccard_df": jaccard_df,
        "methods": methods,
        "aux": aux,
    }


all_files = list_dataset_files(DATA_DIR)
print("Number of datasets:", len(all_files))
all_files[:10]


all_results = []
all_summaries = []
all_jaccard = []
dataset_objects = {}

for fp in all_files:
    print("=" * 110)
    print("Dataset:", os.path.basename(fp))
    out = evaluate_one_dataset(fp)
    dataset_objects[out["name"]] = out

    display(out["results_df"].head())
    all_results.append(out["results_df"])
    all_summaries.append(pd.DataFrame([out["summary_row"]]))
    all_jaccard.append(out["jaccard_df"])

results_all_df = pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()
summary_all_df = pd.concat(all_summaries, ignore_index=True) if all_summaries else pd.DataFrame()
jaccard_all_df = pd.concat(all_jaccard, ignore_index=True) if all_jaccard else pd.DataFrame()

print("\nFinished.")
print("results_all_df shape:", results_all_df.shape)
print("summary_all_df shape:", summary_all_df.shape)
print("jaccard_all_df shape:", jaccard_all_df.shape)


if not summary_all_df.empty:
    tau_cols = [c for c in summary_all_df.columns if c.endswith("_mean")]
    display(summary_all_df[["dataset", "n_nodes", "n_edges", "n_betas"] + tau_cols].sort_values("dataset"))

    print("\nAverage across datasets")
    avg_row = summary_all_df[tau_cols].mean().sort_values(ascending=False)
    display(avg_row.to_frame("avg_tau_across_datasets"))
else:
    print("No summary table available.")


DATASET_TO_INSPECT = None
# Example:
# DATASET_TO_INSPECT = "jazz_withSIR"

if DATASET_TO_INSPECT is None:
    print("Set DATASET_TO_INSPECT to a dataset base name to inspect details.")
elif DATASET_TO_INSPECT not in dataset_objects:
    print(f"{DATASET_TO_INSPECT} not found.")
else:
    obj = dataset_objects[DATASET_TO_INSPECT]
    print("Dataset:", DATASET_TO_INSPECT)
    print("Nodes:", obj["graph"].number_of_nodes(), "Edges:", obj["graph"].number_of_edges())

    detail_cols = [c for c in obj["results_df"].columns if c.endswith("_tau")]
    display(obj["results_df"][["beta_col", "beta_value"] + detail_cols])

    top_methods = obj["methods"]
    df_scores = pd.DataFrame({
        "Node": sorted(obj["graph"].nodes()),
        "CSRM": [top_methods["CSRM"].get(n, np.nan) for n in sorted(obj["graph"].nodes())],
        "Degree": [top_methods["Degree"].get(n, np.nan) for n in sorted(obj["graph"].nodes())],
        "KShell": [top_methods["KShell"].get(n, np.nan) for n in sorted(obj["graph"].nodes())],
        "HIndex": [top_methods["HIndex"].get(n, np.nan) for n in sorted(obj["graph"].nodes())],
        "PageRank": [top_methods["PageRank"].get(n, np.nan) for n in sorted(obj["graph"].nodes())],
        "Betweenness": [top_methods["Betweenness"].get(n, np.nan) for n in sorted(obj["graph"].nodes())],
    })
    display(df_scores.sort_values("CSRM", ascending=False).head(20))


results_path = os.path.join(RESULT_DIR, "csrm_per_beta_results.xlsx")
summary_path = os.path.join(RESULT_DIR, "csrm_summary.xlsx")
jaccard_path = os.path.join(RESULT_DIR, "csrm_jaccard.xlsx")

if not results_all_df.empty:
    with pd.ExcelWriter(results_path, engine="openpyxl") as writer:
        results_all_df.to_excel(writer, sheet_name="per_beta", index=False)

if not summary_all_df.empty:
    with pd.ExcelWriter(summary_path, engine="openpyxl") as writer:
        summary_all_df.to_excel(writer, sheet_name="summary", index=False)

if not jaccard_all_df.empty:
    with pd.ExcelWriter(jaccard_path, engine="openpyxl") as writer:
        jaccard_all_df.to_excel(writer, sheet_name="jaccard", index=False)

print("Saved:")
if os.path.exists(results_path):
    print(" -", results_path)
if os.path.exists(summary_path):
    print(" -", summary_path)
if os.path.exists(jaccard_path):
    print(" -", jaccard_path)

# محاسبه اسپیرمن از scores موجود در dataset_objects
from scipy.stats import spearmanr

spearman_rows = []
node_score_rows = []

for ds_name, obj in dataset_objects.items():
    G = obj['graph']
    methods = obj['methods']  # dict: method_name -> {node: score}
    results_df = obj['results_df']
    
    # خواندن SIR
    filepath = [f for f in all_files if ds_name in f][0]
    data = load_excel_graph_dataset(filepath)
    sir_df = data['sir_df'].copy()
    node_col = data['node_col']
    beta_cols = data['beta_cols']
    beta_map = beta_display_map(beta_cols)
    nodes = sorted(set(G.nodes()) & set(sir_df[node_col].tolist()))
    sir_df = sir_df[sir_df[node_col].isin(nodes)].copy().sort_values(node_col)
    
    # اسپیرمن برای CSRM
    csrm_scores = methods['CSRM']
    for beta_col in beta_cols:
        sir_scores = dict(zip(sir_df[node_col], sir_df[beta_col]))
        aligned_csrm = np.array([csrm_scores.get(n, np.nan) for n in sir_df[node_col]], dtype=float)
        aligned_sir = np.array([sir_scores.get(n, np.nan) for n in sir_df[node_col]], dtype=float)
        mask = np.isfinite(aligned_csrm) & np.isfinite(aligned_sir)
        if mask.sum() >= 3:
            rho, _ = spearmanr(aligned_csrm[mask], aligned_sir[mask])
        else:
            rho = np.nan
        
        # تاو از نتایج قبلی
        tau_row = results_df[results_df['beta_col'] == beta_col]
        tau_val = tau_row['CSRM_tau'].values[0] if len(tau_row) > 0 else np.nan
        
        # ژاکارد از نتایج قبلی
        jac_match = jaccard_all_df[
            (jaccard_all_df['dataset'] == ds_name) &
            (jaccard_all_df['beta_col'] == beta_col) &
            (jaccard_all_df['method'] == 'CSRM') &
            (jaccard_all_df['top_frac'] == 0.05)
        ]
        jac_val = jac_match['jaccard'].values[0] if len(jac_match) > 0 else np.nan
        
        # مونوتونی از summary
        mono_val = obj['summary_row'].get('CSRM_mono', np.nan)
        
        spearman_rows.append({
            'dataset': ds_name, 'method': 'csrm',
            'family': 'core', 'protocol': 'classical',
            'beta': beta_col, 'seed': 42,
            'tau': float(tau_val),
            'spearman': float(rho) if not np.isnan(rho) else np.nan,
            'jaccard_5pct': float(jac_val),
            'monotonicity': float(mono_val),
            'n_common': len(nodes),
        })
    
    # ذخیره امتیاز هر نود
    for node_id, score in csrm_scores.items():
        node_score_rows.append({
            'dataset': ds_name, 'method': 'csrm',
            'node_id': str(node_id), 'csrm_score': float(score),
        })

csrm_full_df = pd.DataFrame(spearman_rows)
csrm_node_scores_df = pd.DataFrame(node_score_rows)

print(f'معیارهای کامل CSRM: {len(csrm_full_df)} ردیف')
print(f'  tau: {csrm_full_df["tau"].notna().sum()}')
print(f'  spearman: {csrm_full_df["spearman"].notna().sum()}')
print(f'  jaccard: {csrm_full_df["jaccard_5pct"].notna().sum()}')
print(f'  monotonicity: {csrm_full_df["monotonicity"].notna().sum()}')
print(f'\nامتیاز نودها: {len(csrm_node_scores_df)} ردیف')

# خلاصه
print(f'\nخلاصه:')
for metric in ['tau', 'spearman', 'jaccard_5pct', 'monotonicity']:
    ds_avg = csrm_full_df.groupby('dataset')[metric].mean()
    print(f'  {metric}: mean={ds_avg.mean():.4f}, std={ds_avg.std():.4f}')

# ذخیره خروجی‌های تکمیلی

# فایل معیارهای کامل (فرمت بنچمارک)
csrm_metrics_path = os.path.join(RESULT_DIR, 'csrm_benchmark_metrics.csv')
csrm_full_df.to_csv(csrm_metrics_path, index=False)
print(f'ذخیره شد: {csrm_metrics_path}')

# فایل امتیاز نودها
csrm_scores_path = os.path.join(RESULT_DIR, 'csrm_node_scores.csv')
csrm_node_scores_df.to_csv(csrm_scores_path, index=False)
print(f'ذخیره شد: {csrm_scores_path}')

# اکسل کامل
csrm_xlsx_path = os.path.join(RESULT_DIR, 'csrm_complete_benchmark.xlsx')
with pd.ExcelWriter(csrm_xlsx_path, engine='openpyxl') as w:
    csrm_full_df.to_excel(w, sheet_name='Metrics', index=False)
    # خلاصه به‌ازای دیتاست
    csrm_summary = csrm_full_df.groupby('dataset').agg(
        tau_mean=('tau', 'mean'), tau_std=('tau', 'std'),
        spearman_mean=('spearman', 'mean'),
        jaccard_mean=('jaccard_5pct', 'mean'),
        monotonicity_mean=('monotonicity', 'mean'),
    ).round(4).reset_index()
    csrm_summary.to_excel(w, sheet_name='Summary', index=False)
print(f'ذخیره شد: {csrm_xlsx_path}')

display(csrm_summary)