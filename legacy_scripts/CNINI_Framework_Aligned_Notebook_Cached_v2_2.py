# Jupyter-only: !pip install openpyxl scipy scikit-learn joblib -q

from pathlib import Path
import zipfile
import sys
import json
import time
import random
import pickle
import hashlib

import numpy as np
import pandas as pd
import networkx as nx
import scipy.io
import scipy.sparse as sp
from scipy.stats import kendalltau
from sklearn.tree import DecisionTreeRegressor
from joblib import dump, load
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Config
# ------------------------------------------------------------
PROJECT_ROOT = Path("/home/ec2-user/SageMaker/BenchmarkPaper")
DATASET_DIR = PROJECT_ROOT / "datasets"
OUTPUT_DIR = PROJECT_ROOT / "cnini_framework_outputs"
CACHE_DIR = PROJECT_ROOT / "cnini_framework_cache"

GRAPH_CACHE = CACHE_DIR / "graphs"
EMB_CACHE = CACHE_DIR / "embeddings"
SIR_CACHE = CACHE_DIR / "sir_labels"
FEAT_CACHE = CACHE_DIR / "features"
MODEL_CACHE = CACHE_DIR / "models"
MAT_CACHE = CACHE_DIR / "mat_files"

for d in [OUTPUT_DIR, CACHE_DIR, GRAPH_CACHE, EMB_CACHE, SIR_CACHE, FEAT_CACHE, MODEL_CACHE, MAT_CACHE]:
    d.mkdir(parents=True, exist_ok=True)

REFINE_ZIP = PROJECT_ROOT / "REFINE-main.zip"
REFINE_DIR = PROJECT_ROOT / "REFINE-main"
if not REFINE_DIR.exists():
    assert REFINE_ZIP.exists(), f"Missing {REFINE_ZIP}"
    with zipfile.ZipFile(REFINE_ZIP, "r") as zf:
        zf.extractall(PROJECT_ROOT)

if str(REFINE_DIR) not in sys.path:
    sys.path.insert(0, str(REFINE_DIR))

from RBQR_NE import RBQR

EMBED_DIM = 128
R_GRID = [round(x, 1) for x in np.arange(0.0, 1.01, 0.1)]
SIR_RUNS_TRAIN = 100
GAMMA = 0.1
RANDOM_SEED = 42
FORCE_REBUILD_CACHE = False
MAX_DATASETS = None
TRAIN_SYNTHETIC_LIMIT = None
CALIBRATION_FRACTION = 0.25

TRUE_BETA_VALUES = [0.01, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

print("PROJECT_ROOT:", PROJECT_ROOT)
print("DATASET_DIR:", DATASET_DIR)
print("OUTPUT_DIR:", OUTPUT_DIR)
print("CACHE_DIR:", CACHE_DIR)
print("REFINE_DIR:", REFINE_DIR)

# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------
def stable_hash(obj):
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False)
    return hashlib.md5(s.encode("utf-8")).hexdigest()

def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def save_pickle(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)

def canonicalize_node_id(x):
    if pd.isna(x):
        return None
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)) and float(x).is_integer():
        return str(int(x))
    return str(x)

def detect_edge_sheet(xls):
    for s in ["Sheet1", "Edges", "Edge", "edge", "edges"]:
        if s in xls.sheet_names:
            return s
    return xls.sheet_names[0]

def detect_sir_sheet(xls):
    for s in ["SIR", "sir", "Sir"]:
        if s in xls.sheet_names:
            return s
    return None

def detect_src_dst_cols(df):
    cols = list(df.columns)
    lowered = {str(c).strip().lower(): c for c in cols}
    src_candidates = ["source", "src", "from", "node1", "u", "source_column"]
    dst_candidates = ["target", "dst", "to", "node2", "v", "target_column"]
    src_col = None
    dst_col = None
    for c in src_candidates:
        if c in lowered:
            src_col = lowered[c]
            break
    for c in dst_candidates:
        if c in lowered:
            dst_col = lowered[c]
            break
    if src_col is None or dst_col is None:
        if len(cols) < 2:
            raise ValueError("Edge sheet must contain at least two columns.")
        src_col, dst_col = cols[0], cols[1]
    return src_col, dst_col

def detect_node_col(df):
    for c in ["Node", "node", "node_id", "id", "ID"]:
        if c in df.columns:
            return c
    raise ValueError("SIR sheet must contain a node identifier column.")

def beta_label_to_value(beta_col, beta_values=TRUE_BETA_VALUES):
    if isinstance(beta_col, str) and beta_col.startswith("Beta_"):
        try:
            idx = int(beta_col.split("_")[-1])
            if 0 <= idx < len(beta_values):
                return float(beta_values[idx])
        except Exception:
            pass
    return np.nan

def load_excel_graph_and_meta(xlsx_path):
    xls = pd.ExcelFile(xlsx_path)
    edge_sheet = detect_edge_sheet(xls)
    df_edges = pd.read_excel(xls, edge_sheet)
    src_col, dst_col = detect_src_dst_cols(df_edges)

    G = nx.Graph()
    for _, row in df_edges.iterrows():
        if pd.isna(row[src_col]) or pd.isna(row[dst_col]):
            continue
        u = canonicalize_node_id(row[src_col])
        v = canonicalize_node_id(row[dst_col])
        if u is not None and v is not None and u != v:
            G.add_edge(u, v)
    G.remove_edges_from(nx.selfloop_edges(G))

    sir_sheet = detect_sir_sheet(xls)
    if sir_sheet is None:
        raise ValueError(f"{xlsx_path.name}: no SIR sheet found")
    df_sir = pd.read_excel(xls, sir_sheet)
    node_col = detect_node_col(df_sir)
    beta_cols = [c for c in df_sir.columns if c != node_col]

    meta = {
        "edge_sheet": edge_sheet,
        "src_col": src_col,
        "dst_col": dst_col,
        "sir_sheet": sir_sheet,
        "node_col": node_col,
        "beta_cols": beta_cols,
    }
    return G, beta_cols, meta

def beta_threshold(G):
    deg = np.array([d for _, d in G.degree()], dtype=float)
    if len(deg) == 0:
        return np.nan
    k1 = deg.mean()
    k2 = (deg**2).mean()
    return np.nan if k2 == 0 else (k1 / k2)

def save_gpickle_compat(G, path):
    with open(path, "wb") as f:
        pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)

def load_gpickle_compat(path):
    with open(path, "rb") as f:
        return pickle.load(f)

# ------------------------------------------------------------
# Synthetic source graphs
# ------------------------------------------------------------
def make_ba_graph(n, m, seed):
    G = nx.barabasi_albert_graph(n=n, m=max(1, m), seed=seed)
    return nx.relabel_nodes(G, lambda x: str(x))

def make_ws_graph(n, k, p, seed):
    if k % 2 == 1:
        k += 1
    G = nx.watts_strogatz_graph(n=n, k=max(2, k), p=p, seed=seed)
    return nx.relabel_nodes(G, lambda x: str(x))

def make_er_graph(n, p, seed):
    G = nx.erdos_renyi_graph(n=n, p=p, seed=seed)
    if G.number_of_nodes() > 0 and not nx.is_connected(G):
        largest = max(nx.connected_components(G), key=len)
        G = G.subgraph(largest).copy()
    return nx.relabel_nodes(G, lambda x: str(x))

def synth_train_specs():
    specs = []
    for i, (n, avg_deg) in enumerate([(200,12),(200,20),(400,8),(400,16),(800,4),(800,10),(1000,2),(1000,6)], start=1):
        specs.append(("BA", dict(n=n, m=max(1, avg_deg//2), seed=100+i)))
    for i, (n, avg_deg, p) in enumerate([(200,12,0.1),(200,18,0.1),(400,8,0.1),(400,16,0.1),(800,4,0.1),(800,10,0.1),(1000,2,0.1),(1000,6,0.1)], start=1):
        specs.append(("WS", dict(n=n, k=avg_deg, p=p, seed=200+i)))
    for i, (n, avg_deg) in enumerate([(200,10),(200,20),(400,8),(400,16),(800,6),(800,8),(1000,6),(1000,8)], start=1):
        p = avg_deg / max(1, (n - 1))
        specs.append(("ER", dict(n=n, p=p, seed=300+i)))
    if TRAIN_SYNTHETIC_LIMIT is not None:
        specs = specs[:TRAIN_SYNTHETIC_LIMIT]
    return specs

def graph_cache_key(kind, kwargs):
    return f"{kind}_{stable_hash(kwargs)}"

def get_or_build_synthetic_graph(kind, kwargs):
    key = graph_cache_key(kind, kwargs)
    path = GRAPH_CACHE / f"{key}.gpickle"
    if path.exists() and not FORCE_REBUILD_CACHE:
        return load_gpickle_compat(path), key, True

    if kind == "BA":
        G = make_ba_graph(**kwargs)
    elif kind == "WS":
        G = make_ws_graph(**kwargs)
    elif kind == "ER":
        G = make_er_graph(**kwargs)
    else:
        raise ValueError(kind)

    save_gpickle_compat(G, path)
    return G, key, False

def split_specs_for_train_and_calibration(specs, calibration_fraction=0.25):
    grouped = {}
    for kind, kwargs in specs:
        grouped.setdefault(kind, []).append((kind, kwargs))

    train_specs, calib_specs = [], []
    for kind, items in grouped.items():
        items = sorted(items, key=lambda x: stable_hash({"kind": x[0], "kwargs": x[1]}))
        n_calib = max(1, int(round(len(items) * calibration_fraction)))
        calib_specs.extend(items[-n_calib:])
        train_specs.extend(items[:-n_calib])
    return train_specs, calib_specs

# ------------------------------------------------------------
# REFINE embedding and CNINI features
# ------------------------------------------------------------
def save_graph_to_mat_for_refine(G, mat_path):
    nodes = sorted(G.nodes())
    node2idx = {n: i for i, n in enumerate(nodes)}
    rows, cols = [], []
    for u, v in G.edges():
        i, j = node2idx[u], node2idx[v]
        rows.extend([i, j])
        cols.extend([j, i])
    data = np.ones(len(rows), dtype=np.float32)
    A = sp.csr_matrix((data, (rows, cols)), shape=(len(nodes), len(nodes)), dtype=np.float32)
    scipy.io.savemat(mat_path, {"network": A})
    return nodes

def refine_embedding_official_cached(G, cache_key, dim=128):
    emb_path = EMB_CACHE / f"{cache_key}_d{dim}.npz"
    if emb_path.exists() and not FORCE_REBUILD_CACHE:
        z = np.load(emb_path, allow_pickle=True)
        return z["nodes"].tolist(), z["emb"], True

    mat_path = MAT_CACHE / f"{cache_key}.mat"
    out1 = MAT_CACHE / f"{cache_key}_sparse.emb"
    out2 = MAT_CACHE / f"{cache_key}_spectral.emb"

    nodes = save_graph_to_mat_for_refine(G, mat_path)
    model = RBQR(str(mat_path), str(out1), str(out2), dim)
    features_matrix = model.pre_factorization(model.matrix0, model.matrix0)
    embeddings_matrix = model.taylor_expansion(model.matrix0, features_matrix)
    emb = np.asarray(embeddings_matrix, dtype=float)

    np.savez_compressed(emb_path, nodes=np.array(nodes, dtype=object), emb=emb)
    return nodes, emb, False

def normalized_degree_vector(G, nodes):
    deg = np.array([G.degree(n) for n in nodes], dtype=float)
    dmin, dmax = deg.min(), deg.max()
    if dmax == dmin:
        return np.zeros_like(deg, dtype=float)
    return (deg - dmin) / (dmax - dmin)

def cnini_features_cached(G, cache_key, dim=128):
    feat_path = FEAT_CACHE / f"{cache_key}_d{dim}.npz"
    if feat_path.exists() and not FORCE_REBUILD_CACHE:
        z = np.load(feat_path, allow_pickle=True)
        return z["nodes"].tolist(), z["X"], True

    nodes, emb, _ = refine_embedding_official_cached(G, cache_key, dim=dim)
    dnorm = normalized_degree_vector(G, nodes).reshape(-1, 1)
    X = np.concatenate([emb, dnorm], axis=1)

    np.savez_compressed(feat_path, nodes=np.array(nodes, dtype=object), X=X)
    return nodes, X, False

# ------------------------------------------------------------
# Synthetic SIR labels for source-side training/calibration
# ------------------------------------------------------------
def sir_label_single_seed(G, seed, beta, gamma=0.1, runs=100):
    nodes = list(G.nodes())
    n = len(nodes)
    if n == 0:
        return 0.0
    total = 0.0
    for _ in range(runs):
        infected = {seed}
        recovered = set()
        susceptible = set(nodes)
        susceptible.discard(seed)
        while infected:
            next_infected = set()
            for u in infected:
                for v in G.neighbors(u):
                    if v in susceptible and random.random() < beta:
                        next_infected.add(v)
                if random.random() < gamma:
                    recovered.add(u)
                else:
                    next_infected.add(u)
            infected = set()
            for u in next_infected:
                if u in recovered:
                    continue
                if u in susceptible:
                    susceptible.remove(u)
                infected.add(u)
        total += (n - len(susceptible))
    return total / (runs * n)

def sir_labels_for_graph_cached(G, cache_key, beta, gamma=0.1, runs=100):
    sir_key = stable_hash({"cache_key": cache_key, "beta": beta, "gamma": gamma, "runs": runs})
    sir_path = SIR_CACHE / f"{sir_key}.pkl"
    if sir_path.exists() and not FORCE_REBUILD_CACHE:
        return load_pickle(sir_path), True
    labels = {n: sir_label_single_seed(G, n, beta, gamma=gamma, runs=runs) for n in G.nodes()}
    save_pickle(labels, sir_path)
    return labels, False

def fni_scores(G, nodes, X, model, r):
    pred = model.predict(X)
    pred_dict = {n: float(s) for n, s in zip(nodes, pred)}
    scores = {}
    for v in nodes:
        s = pred_dict[v]
        neigh_term = 0.0
        for u in G.neighbors(v):
            if u in pred_dict:
                neigh_term += G.degree(u) * pred_dict[u]
        scores[v] = s + r * neigh_term
    return scores

def tau_from_scores(score_dict, sir_dict):
    common = sorted(set(score_dict.keys()) & set(sir_dict.keys()))
    if len(common) < 2:
        return np.nan
    x = np.array([score_dict[n] for n in common], dtype=float)
    y = np.array([sir_dict[n] for n in common], dtype=float)
    tau, _ = kendalltau(x, y)
    return float(tau) if tau == tau else np.nan

# ------------------------------------------------------------
# Train/load one global CNINI model and calibrate/load one global r*
# (cache-aware; aligned with the old train_cnini_cached spirit)
# ------------------------------------------------------------
def prepare_graph_record(kind, kwargs, dim=128):
    G, gkey, graph_from_cache = get_or_build_synthetic_graph(kind, kwargs)
    bth = beta_threshold(G)
    beta = np.nan if np.isnan(bth) else max(0.01, round(bth + 0.01, 2))
    nodes, X, feat_from_cache = cnini_features_cached(G, gkey, dim=dim)
    labels, sir_from_cache = sir_labels_for_graph_cached(
        G, gkey, beta=beta, gamma=GAMMA, runs=SIR_RUNS_TRAIN
    )
    y = np.array([labels[n] for n in nodes], dtype=float)
    info = {
        "kind": kind,
        "graph_cache_key": gkey,
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "beta_th": bth,
        "beta_used": beta,
        "graph_from_cache": graph_from_cache,
        "features_from_cache": feat_from_cache,
        "sir_from_cache": sir_from_cache,
    }
    return G, nodes, X, labels, y, info


def train_global_cnini_and_rstar_cached():
    all_specs = synth_train_specs()
    train_specs, calib_specs = split_specs_for_train_and_calibration(
        all_specs, calibration_fraction=CALIBRATION_FRACTION
    )

    print("Total synthetic graphs:", len(all_specs))
    print("Train synthetic graphs:", len(train_specs))
    print("Calibration synthetic graphs:", len(calib_specs))

    bundle_key = stable_hash({
        "model": "CNINI_framework_aligned",
        "dim": EMBED_DIM,
        "sir_runs_train": SIR_RUNS_TRAIN,
        "gamma": GAMMA,
        "seed": RANDOM_SEED,
        "train_specs": train_specs,
        "calib_specs": calib_specs,
        "r_grid": list(R_GRID),
    })

    model_path = MODEL_CACHE / f"{bundle_key}.joblib"
    traininfo_xlsx = MODEL_CACHE / f"{bundle_key}_traininfo.xlsx"
    traininfo_pkl = MODEL_CACHE / f"{bundle_key}_traininfo.pkl"
    calibration_csv = MODEL_CACHE / f"{bundle_key}_calibration.csv"
    calibration_pkl = MODEL_CACHE / f"{bundle_key}_calibration.pkl"
    rtable_csv = MODEL_CACHE / f"{bundle_key}_rtable.csv"
    rtable_pkl = MODEL_CACHE / f"{bundle_key}_rtable.pkl"
    meta_pkl = MODEL_CACHE / f"{bundle_key}_meta.pkl"

    cache_ready = (
        model_path.exists()
        and traininfo_pkl.exists()
        and calibration_pkl.exists()
        and rtable_pkl.exists()
        and meta_pkl.exists()
        and (not FORCE_REBUILD_CACHE)
    )

    if cache_ready:
        print("Loading cached CNINI model + global r* calibration ...")
        cnini_model = load(model_path)
        traininfo_df = load_pickle(traininfo_pkl)
        calibration_df = load_pickle(calibration_pkl)
        r_table = load_pickle(rtable_pkl)
        meta_obj = load_pickle(meta_pkl)
        r_star = float(meta_obj["r_star"])
        loaded_from_cache = True
    else:
        print("Training CNINI model from scratch ...")

        X_train, y_train, train_rows = [], [], []
        for kind, kwargs in train_specs:
            G, nodes, X, labels, y, info = prepare_graph_record(kind, kwargs, dim=EMBED_DIM)
            X_train.append(X)
            y_train.append(y)
            train_rows.append(info)
            print(
                f"TRAIN | {kind} | N={info['n_nodes']} "
                f"E={info['n_edges']} beta={info['beta_used']}"
            )

        X_train = np.vstack(X_train)
        y_train = np.concatenate(y_train)

        cnini_model = DecisionTreeRegressor(random_state=RANDOM_SEED)
        cnini_model.fit(X_train, y_train)

        traininfo_df = pd.DataFrame(train_rows)

        calibration_rows = []
        for kind, kwargs in calib_specs:
            G, nodes, X, labels, y, info = prepare_graph_record(kind, kwargs, dim=EMBED_DIM)
            for r in R_GRID:
                scores = fni_scores(G, nodes, X, cnini_model, r)
                tau = tau_from_scores(scores, labels)
                calibration_rows.append({
                    "kind": kind,
                    "graph_cache_key": info["graph_cache_key"],
                    "n_nodes": info["n_nodes"],
                    "n_edges": info["n_edges"],
                    "beta_used": info["beta_used"],
                    "r": r,
                    "tau": tau,
                })

        calibration_df = pd.DataFrame(calibration_rows)
        r_table = (
            calibration_df.groupby("r", as_index=False)["tau"]
            .mean()
            .rename(columns={"tau": "mean_tau"})
        )
        r_star = float(
            r_table.sort_values(["mean_tau", "r"], ascending=[False, True]).iloc[0]["r"]
        )

        dump(cnini_model, model_path)
        traininfo_df.to_excel(traininfo_xlsx, index=False)
        traininfo_df.to_pickle(traininfo_pkl)
        calibration_df.to_csv(calibration_csv, index=False)
        calibration_df.to_pickle(calibration_pkl)
        r_table.to_csv(rtable_csv, index=False)
        r_table.to_pickle(rtable_pkl)
        save_pickle({
            "r_star": r_star,
            "bundle_key": bundle_key,
            "train_specs": train_specs,
            "calib_specs": calib_specs,
        }, meta_pkl)

        loaded_from_cache = False

    print("Chosen global r* =", r_star)
    print("Loaded from cache =", loaded_from_cache)
    display(r_table.sort_values("r"))

    cache_paths = {
        "model_path": str(model_path),
        "traininfo_xlsx": str(traininfo_xlsx),
        "calibration_csv": str(calibration_csv),
        "rtable_csv": str(rtable_csv),
        "meta_pkl": str(meta_pkl),
    }

    return cnini_model, r_star, traininfo_df, calibration_df, r_table, cache_paths, loaded_from_cache


cnini_model, r_star, traininfo_df, calibration_df, r_table, cnini_cache_paths, cnini_model_from_cache = train_global_cnini_and_rstar_cached()
print("CNINI cache files:")
for k, v in cnini_cache_paths.items():
    print(f"  {k}: {v}")

# ------------------------------------------------------------
# Save source-side training and calibration summaries
# ------------------------------------------------------------
with pd.ExcelWriter(OUTPUT_DIR / "cnini_training_and_calibration.xlsx", engine="openpyxl") as writer:
    traininfo_df.to_excel(writer, sheet_name="TrainGraphs", index=False)
    calibration_df.to_excel(writer, sheet_name="CalibrationRaw", index=False)
    r_table.to_excel(writer, sheet_name="RGridSummary", index=False)

plt.figure(figsize=(7, 4))
plt.plot(r_table["r"], r_table["mean_tau"], marker="o")
plt.xlabel("r")
plt.ylabel("mean tau on synthetic calibration graphs")
plt.title("CNINI global calibration of r*")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "cnini_r_calibration_curve.png", dpi=150)
plt.show()

# ------------------------------------------------------------
# Dataset discovery
# ------------------------------------------------------------
xlsx_files = sorted(DATASET_DIR.glob("*.xlsx"))
if MAX_DATASETS is not None:
    xlsx_files = xlsx_files[:MAX_DATASETS]

print("Found", len(xlsx_files), "Excel dataset files")
for p in xlsx_files:
    print("-", p.name)

# ------------------------------------------------------------
# Framework-aligned CNINI inference on target datasets
# ------------------------------------------------------------
node_score_rows = []
dataset_meta_rows = []
dataset_debug_previews = []

for xlsx in xlsx_files:
    print("=" * 100)
    print("Dataset:", xlsx.name)

    G, beta_cols, load_meta = load_excel_graph_and_meta(xlsx)
    print(f"Nodes={G.number_of_nodes()}, Edges={G.number_of_edges()}, Betas={len(beta_cols)}")

    eval_key = f"eval_{xlsx.stem}"
    t0 = time.time()
    nodes, X, eval_from_cache = cnini_features_cached(G, eval_key, dim=EMBED_DIM)
    refine_time = time.time() - t0

    score_start = time.time()
    score_dict = fni_scores(G, nodes, X, cnini_model, r_star)
    score_time = time.time() - score_start

    nodes_sorted = list(score_dict.keys())
    score_values = np.array([score_dict[n] for n in nodes_sorted], dtype=float)
    score_rank = pd.Series(score_values).rank(method="average", ascending=False).astype(float).tolist()

    node_score_df = pd.DataFrame({
        "dataset": xlsx.stem,
        "method": "cnini",
        "node_id": nodes_sorted,
        "cnini_score": score_values,
        "score_rank_desc": score_rank,
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "embed_dim": EMBED_DIM,
        "r_star": r_star,
        "refine_time_sec": refine_time,
        "score_infer_time_sec": score_time,
        "features_from_cache": eval_from_cache,
    })
    node_score_rows.append(node_score_df)

    dataset_meta_rows.append({
        "dataset": xlsx.stem,
        "method": "cnini",
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "n_betas": len(beta_cols),
        "beta_cols": json.dumps(beta_cols),
        "beta_values": json.dumps([beta_label_to_value(b) for b in beta_cols]),
        "embed_dim": EMBED_DIM,
        "r_star": r_star,
        "refine_time_sec": refine_time,
        "score_infer_time_sec": score_time,
        "features_from_cache": bool(eval_from_cache),
        "cnini_unique_scores": int(len(np.unique(np.round(score_values, 12)))),
        "edge_sheet": load_meta["edge_sheet"],
        "src_col": str(load_meta["src_col"]),
        "dst_col": str(load_meta["dst_col"]),
        "sir_sheet": load_meta["sir_sheet"],
        "node_col": load_meta["node_col"],
    })

    preview_df = node_score_df.sort_values("cnini_score", ascending=False).head(10)
    dataset_debug_previews.append((xlsx.stem, preview_df))

    print("Top CNINI nodes:")
    print(preview_df[["node_id", "cnini_score"]].to_string(index=False))

# ------------------------------------------------------------
# Save framework-friendly outputs
# ------------------------------------------------------------
all_node_scores_df = pd.concat(node_score_rows, ignore_index=True) if node_score_rows else pd.DataFrame()
dataset_meta_df = pd.DataFrame(dataset_meta_rows)

workbook_path = OUTPUT_DIR / "cnini_framework_outputs.xlsx"
csv_scores_path = OUTPUT_DIR / "cnini_node_scores.csv"
csv_meta_path = OUTPUT_DIR / "cnini_dataset_meta.csv"

with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
    all_node_scores_df.to_excel(writer, sheet_name="AllNodeScores", index=False)
    dataset_meta_df.to_excel(writer, sheet_name="DatasetMeta", index=False)

all_node_scores_df.to_csv(csv_scores_path, index=False)
dataset_meta_df.to_csv(csv_meta_path, index=False)

print("Saved:")
print(workbook_path)
print(csv_scores_path)
print(csv_meta_path)
print(OUTPUT_DIR / "cnini_training_and_calibration.xlsx")
print(OUTPUT_DIR / "cnini_r_calibration_curve.png")

# ------------------------------------------------------------
# Preview
# ------------------------------------------------------------
display(dataset_meta_df.head())

if len(all_node_scores_df) > 0:
    display(all_node_scores_df.head())

if len(dataset_debug_previews) > 0:
    print("Preview top nodes for:", dataset_debug_previews[0][0])
    display(dataset_debug_previews[0][1])