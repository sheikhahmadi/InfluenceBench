# Optional installs
# Jupyter-only: !pip install -q openpyxl scikit-learn scipy networkx matplotlib pandas

import os
import time
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
import scipy.sparse as sp
import matplotlib.pyplot as plt

from scipy import stats
from sklearn.svm import SVR
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import KFold, GridSearchCV

warnings.filterwarnings('ignore')
np.random.seed(42)

# ============================================================
# Paths and configuration
# ============================================================
DATASET_DIR = Path('/home/ec2-user/SageMaker/BenchmarkPaper/datasets')
if not DATASET_DIR.exists():
    DATASET_DIR = Path('datasets')

OUTPUT_DIR = Path('/home/ec2-user/SageMaker/BenchmarkPaper/results/eml_framework_outputs')
if not OUTPUT_DIR.parent.exists():
    OUTPUT_DIR = Path('eml_framework_outputs')

SCORES_DIR = OUTPUT_DIR / 'scores'
METRICS_DIR = OUTPUT_DIR / 'metrics'
FIGURES_DIR = OUTPUT_DIR / 'figures'
for d in [OUTPUT_DIR, SCORES_DIR, METRICS_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# EML parameters
ALPHA1 = 1.0
ALPHA2 = 1.0
ALPHA_NEIGHBOR = 0.25

SAMPLING_METHOD = 'uniform'   # 'uniform' or 'cluster'
SAMPLE_FRAC = 0.005
MIN_TRAIN_SAMPLES = 10
RANDOM_STATE = 42

USE_GRID_SEARCH = True
CV_FOLDS = 3
SVR_PARAM_GRID = {
    'C': [1, 10, 100],
    'gamma': ['scale', 0.01, 0.1],
    'epsilon': [0.001, 0.01, 0.05],
}

CLUSTER_SVD_DIM = 16
CLUSTER_K = None

BETWEENNESS_APPROX_THRESHOLD = 3000
BETWEENNESS_SAMPLE_K = 500
MAX_DATASETS = None

print('Working directory:', Path.cwd())
print('Dataset dir:', DATASET_DIR)
print('Output dir :', OUTPUT_DIR)
print('Dataset dir exists:', DATASET_DIR.exists())
if DATASET_DIR.exists():
    files = sorted([p.name for p in DATASET_DIR.glob('*.xlsx')])
    print('Found xlsx files:', len(files))
    print(files)

# ============================================================
# Helpers
# ============================================================
def normalize_node_id(x):
    if pd.isna(x):
        return None
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)) and float(x).is_integer():
        return str(int(x))
    return str(x)


def load_dataset_xlsx(path):
    xls = pd.ExcelFile(path)
    edge_sheet = 'Sheet1' if 'Sheet1' in xls.sheet_names else xls.sheet_names[0]
    sir_sheet = 'SIR' if 'SIR' in xls.sheet_names else xls.sheet_names[-1]

    df_edges = pd.read_excel(path, sheet_name=edge_sheet)
    if df_edges.shape[1] < 2:
        raise ValueError(f'Edge sheet in {path.name} has fewer than 2 columns.')

    G = nx.Graph()
    for _, row in df_edges.iloc[:, :2].iterrows():
        u = normalize_node_id(row.iloc[0])
        v = normalize_node_id(row.iloc[1])
        if u is None or v is None or u == v:
            continue
        G.add_edge(u, v)
    G.remove_edges_from(nx.selfloop_edges(G))

    df_sir = pd.read_excel(path, sheet_name=sir_sheet)
    if 'Node' not in df_sir.columns:
        df_sir = df_sir.rename(columns={df_sir.columns[0]: 'Node'})
    df_sir['Node'] = df_sir['Node'].map(normalize_node_id)
    beta_cols = [c for c in df_sir.columns if c != 'Node']

    sir_by_beta = {}
    for c in beta_cols:
        sub = df_sir[['Node', c]].dropna().copy()
        sir_by_beta[c] = dict(zip(sub['Node'].astype(str), sub[c].astype(float)))

    return G, df_sir, beta_cols, sir_by_beta


def estimate_beta_threshold(G):
    deg = np.array([d for _, d in G.degree()], dtype=float)
    if len(deg) == 0 or deg.mean() == 0:
        return np.nan
    mean_k = deg.mean()
    mean_k2 = (deg ** 2).mean()
    denom = max(mean_k2 - mean_k, 1e-12)
    return float(mean_k / denom)


def degree_dict(G):
    return {n: int(d) for n, d in G.degree()}


def neighbor_degree_dict(G):
    out = {}
    for n in G.nodes():
        out[n] = float(sum(G.degree(nb) for nb in G.neighbors(n)))
    return out


def extended_coreness_dict(G):
    ks = nx.core_number(G)
    eks = {}
    for n in G.nodes():
        nbrs = list(G.neighbors(n))
        eks[n] = float(ks[n] + sum(ks[nb] for nb in nbrs))
    return ks, eks


def build_feature_matrix(G, alpha1=1.0, alpha2=1.0):
    nodes = sorted(map(str, G.nodes()))
    idx = {n: i for i, n in enumerate(nodes)}
    degree = degree_dict(G)
    ks, eks = extended_coreness_dict(G)

    rows, cols = [], []
    for u, v in G.edges():
        iu, iv = idx[str(u)], idx[str(v)]
        rows.extend([iu, iv])
        cols.extend([iv, iu])
    data = np.ones(len(rows), dtype=float)
    n = len(nodes)
    A = sp.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=float)

    dvec = np.array([degree[n] for n in nodes], dtype=float).reshape(-1, 1)
    evec = np.array([eks[n] for n in nodes], dtype=float).reshape(-1, 1)
    X = np.hstack([alpha1 * dvec, alpha2 * evec])
    return X, A, nodes, idx, degree, ks, eks


def choose_sample_size(n):
    return max(MIN_TRAIN_SAMPLES, int(math.ceil(SAMPLE_FRAC * n)))


def sample_uniform(nodes, sample_size, seed=42):
    rng = np.random.default_rng(seed)
    sample_size = min(sample_size, len(nodes))
    return sorted(rng.choice(len(nodes), size=sample_size, replace=False).tolist())


def sample_cluster(X, sample_size, seed=42):
    n = X.shape[0]
    sample_size = min(sample_size, n)
    if sample_size >= n:
        return list(range(n))

    svd_dim = min(CLUSTER_SVD_DIM, max(1, min(X.shape[1], n - 1)))
    X_red = X
    if X.shape[1] > 1 and svd_dim < X.shape[1]:
        X_red = TruncatedSVD(n_components=svd_dim, random_state=seed).fit_transform(X)

    k = CLUSTER_K if CLUSTER_K is not None else max(2, int(round(np.sqrt(sample_size))))
    k = min(k, n)
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=min(1024, n))
    labels = km.fit_predict(X_red)

    per_cluster = {c: np.where(labels == c)[0].tolist() for c in range(k)}
    chosen = []
    rng = np.random.default_rng(seed)

    sizes = {c: len(v) for c, v in per_cluster.items()}
    total = sum(sizes.values())
    alloc = {c: max(1, int(round(sample_size * sizes[c] / total))) for c in per_cluster}
    while sum(alloc.values()) > sample_size:
        c = max(alloc, key=alloc.get)
        if alloc[c] > 1:
            alloc[c] -= 1
        else:
            break
    while sum(alloc.values()) < sample_size:
        c = max(sizes, key=sizes.get)
        alloc[c] += 1

    for c, ids in per_cluster.items():
        take = min(alloc[c], len(ids))
        chosen.extend(rng.choice(ids, size=take, replace=False).tolist())

    chosen = sorted(set(chosen))
    if len(chosen) < sample_size:
        remaining = sorted(set(range(n)) - set(chosen))
        extra = rng.choice(remaining, size=min(sample_size - len(chosen), len(remaining)), replace=False).tolist()
        chosen = sorted(chosen + extra)
    return chosen[:sample_size]


def fit_svr(X_train, y_train, seed=42):
    if len(np.unique(y_train)) < 2:
        model = SVR(C=10.0, gamma='scale', epsilon=0.01)
        model.fit(X_train, y_train)
        return model

    if USE_GRID_SEARCH:
        n_splits = min(CV_FOLDS, len(y_train))
        n_splits = max(2, n_splits)
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        gs = GridSearchCV(SVR(), SVR_PARAM_GRID, scoring='neg_mean_squared_error', cv=cv, n_jobs=-1)
        gs.fit(X_train, y_train)
        return gs.best_estimator_

    model = SVR(C=10.0, gamma='scale', epsilon=0.01)
    model.fit(X_train, y_train)
    return model


def eml_score_from_predictions(G, nodes, pred, alpha_neighbor=0.25):
    pred_map = {node: float(pred[i]) for i, node in enumerate(nodes)}
    final = {}
    for node in nodes:
        neigh = list(G.neighbors(node))
        if len(neigh) == 0:
            final[node] = pred_map[node]
        else:
            neigh_mean = float(np.mean([pred_map[str(nb)] for nb in neigh]))
            final[node] = float(pred_map[node] + alpha_neighbor * neigh_mean)
    return final


def kendall_tau_from_dicts(score_dict, gt_dict):
    common = [n for n in score_dict if n in gt_dict]
    if len(common) < 2:
        return np.nan
    a = np.array([score_dict[n] for n in common], dtype=float)
    b = np.array([gt_dict[n] for n in common], dtype=float)
    tau, _ = stats.kendalltau(a, b)
    return float(tau) if tau is not None else np.nan


def spearman_rho_from_dicts(score_dict, gt_dict):
    common = [n for n in score_dict if n in gt_dict]
    if len(common) < 2:
        return np.nan
    a = np.array([score_dict[n] for n in common], dtype=float)
    b = np.array([gt_dict[n] for n in common], dtype=float)
    rho, _ = stats.spearmanr(a, b)
    return float(rho) if rho is not None else np.nan


def jaccard_at_k(score_dict, gt_dict, frac=0.05):
    common = [n for n in score_dict if n in gt_dict]
    if len(common) == 0:
        return np.nan
    k = max(1, int(round(frac * len(common))))
    pred_top = set(sorted(common, key=lambda n: score_dict[n], reverse=True)[:k])
    gt_top = set(sorted(common, key=lambda n: gt_dict[n], reverse=True)[:k])
    den = len(pred_top | gt_top)
    return float(len(pred_top & gt_top) / den) if den > 0 else np.nan


def approximate_betweenness(G):
    n = G.number_of_nodes()
    if n <= BETWEENNESS_APPROX_THRESHOLD:
        return nx.betweenness_centrality(G, normalized=True)
    k = min(BETWEENNESS_SAMPLE_K, max(10, int(np.sqrt(n))))
    return nx.betweenness_centrality(G, k=k, normalized=True, seed=RANDOM_STATE)

# Discover datasets
all_dataset_files = sorted(DATASET_DIR.glob('*.xlsx'))
if MAX_DATASETS is not None:
    all_dataset_files = all_dataset_files[:MAX_DATASETS]

print('Datasets to run:', len(all_dataset_files))
for p in all_dataset_files:
    print(' -', p.name)

# Quick sanity check on first dataset
if len(all_dataset_files) > 0:
    fp = all_dataset_files[0]
    G, df_sir, beta_cols, sir_by_beta = load_dataset_xlsx(fp)
    X, A, nodes, idx, degree, ks, eks = build_feature_matrix(G, ALPHA1, ALPHA2)
    sample_size = choose_sample_size(len(nodes))
    sample_idx = sample_uniform(nodes, sample_size, RANDOM_STATE) if SAMPLING_METHOD == 'uniform' else sample_cluster(X, sample_size, RANDOM_STATE)
    print('Dataset:', fp.name)
    print('Nodes:', G.number_of_nodes(), 'Edges:', G.number_of_edges())
    print('Feature matrix shape:', X.shape)
    print('Sample size:', len(sample_idx))
    print('Beta columns:', beta_cols)

# ============================================================
# Main run: EML only, framework-aligned outputs
# ============================================================
all_metrics_rows = []
all_node_score_rows = []
dataset_summary_rows = []
run_errors = []

for dataset_path in all_dataset_files:
    print('=' * 100)
    print('Dataset:', dataset_path.name)
    dataset_t0 = time.time()
    try:
        G, df_sir, beta_cols, sir_by_beta = load_dataset_xlsx(dataset_path)
        X, A, nodes, idx, degree, ks, eks = build_feature_matrix(G, ALPHA1, ALPHA2)
        n = len(nodes)
        beta_th = estimate_beta_threshold(G)

        print(f'Nodes={G.number_of_nodes()}, Edges={G.number_of_edges()}, Betas={len(beta_cols)}')
        print('Estimated beta_th =', beta_th)

        sample_size = choose_sample_size(n)
        if SAMPLING_METHOD == 'uniform':
            sample_idx = sample_uniform(nodes, sample_size, RANDOM_STATE)
        else:
            sample_idx = sample_cluster(X, sample_size, RANDOM_STATE)
        train_nodes = [nodes[i] for i in sample_idx]
        print('Sampling method:', SAMPLING_METHOD, '| train samples =', len(train_nodes))

        beta_metric_rows = []
        last_score_dict = None

        for beta_col in beta_cols:
            gt = sir_by_beta[beta_col]
            common_train_nodes = [node for node in train_nodes if node in gt]
            if len(common_train_nodes) < 3:
                print(f'  Skipping {beta_col}: too few labeled sampled nodes ({len(common_train_nodes)})')
                continue

            train_idx = [idx[node] for node in common_train_nodes]
            X_train = X[train_idx]
            y_train = np.array([gt[node] for node in common_train_nodes], dtype=float)

            train_t0 = time.time()
            model = fit_svr(X_train, y_train, seed=RANDOM_STATE)
            y_pred = model.predict(X)
            eml_scores = eml_score_from_predictions(G, nodes, y_pred, alpha_neighbor=ALPHA_NEIGHBOR)
            train_time = time.time() - train_t0

            tau = kendall_tau_from_dicts(eml_scores, gt)
            rho = spearman_rho_from_dicts(eml_scores, gt)
            jac = jaccard_at_k(eml_scores, gt, frac=0.05)

            row = {
                'dataset': dataset_path.stem,
                'method': 'eml',
                'beta_col': beta_col,
                'kendall_tau': tau,
                'spearman_rho': rho,
                'jaccard_at_5pct': jac,
                'n_nodes_graph': G.number_of_nodes(),
                'n_edges_graph': G.number_of_edges(),
                'n_train_samples': len(common_train_nodes),
                'sample_frac_config': SAMPLE_FRAC,
                'sampling_method': SAMPLING_METHOD,
                'alpha1': ALPHA1,
                'alpha2': ALPHA2,
                'alpha_neighbor': ALPHA_NEIGHBOR,
                'beta_th_est': beta_th,
                'runtime_sec': train_time,
            }
            all_metrics_rows.append(row)
            beta_metric_rows.append(row)

            for node in nodes:
                all_node_score_rows.append({
                    'dataset': dataset_path.stem,
                    'method': 'eml',
                    'beta_col': beta_col,
                    'node_id': node,
                    'eml_score': float(eml_scores[node]),
                    'sir_value': float(gt[node]) if node in gt else np.nan,
                    'n_nodes': G.number_of_nodes(),
                    'n_edges': G.number_of_edges(),
                })
            last_score_dict = eml_scores
            print(f'  {beta_col}: tau={tau:.4f} rho={rho:.4f} jaccard@5%={jac:.4f} train_n={len(common_train_nodes)}')

        dataset_runtime = time.time() - dataset_t0
        beta_metric_df = pd.DataFrame(beta_metric_rows)
        if len(beta_metric_df) > 0:
            summary_row = {
                'dataset': dataset_path.stem,
                'method': 'eml',
                'n_nodes_graph': G.number_of_nodes(),
                'n_edges_graph': G.number_of_edges(),
                'n_beta': len(beta_metric_df),
                'tau_mean': beta_metric_df['kendall_tau'].mean(),
                'tau_std': beta_metric_df['kendall_tau'].std(ddof=0),
                'rho_mean': beta_metric_df['spearman_rho'].mean(),
                'jaccard_at_5pct_mean': beta_metric_df['jaccard_at_5pct'].mean(),
                'runtime_sec_total': dataset_runtime,
                'runtime_sec_mean_beta': beta_metric_df['runtime_sec'].mean(),
                'beta_th_est': beta_th,
                'sampling_method': SAMPLING_METHOD,
                'sample_frac_config': SAMPLE_FRAC,
            }
            dataset_summary_rows.append(summary_row)
            pd.DataFrame(beta_metric_rows).to_csv(METRICS_DIR / f'{dataset_path.stem}_eml_metrics.csv', index=False)
            if last_score_dict is not None:
                pd.DataFrame({'node_id': list(last_score_dict.keys()), 'eml_score': list(last_score_dict.values())}).to_csv(
                    SCORES_DIR / f'{dataset_path.stem}_eml_scores_lastbeta.csv', index=False
                )
            print(f"Done | tau_mean={summary_row['tau_mean']:.4f} | total_runtime={dataset_runtime:.2f}s")
        else:
            print('No usable beta rows for this dataset.')

    except Exception as e:
        run_errors.append({'dataset': dataset_path.stem, 'error': repr(e)})
        print('ERROR:', repr(e))

all_metrics_df = pd.DataFrame(all_metrics_rows)
all_node_scores_df = pd.DataFrame(all_node_score_rows)
dataset_summary_df = pd.DataFrame(dataset_summary_rows)
run_errors_df = pd.DataFrame(run_errors)

print('\nCompleted datasets:', dataset_summary_df['dataset'].nunique() if len(dataset_summary_df) else 0)
print('Total metric rows:', len(all_metrics_df))
print('Total score rows :', len(all_node_scores_df))
print('Errors:', len(run_errors_df))

# ============================================================
# Save framework-aligned outputs
# ============================================================
all_metrics_path = OUTPUT_DIR / 'eml_framework_metrics.csv'
summary_path = OUTPUT_DIR / 'eml_framework_summary.csv'
node_scores_path = OUTPUT_DIR / 'eml_node_scores_all_beta.csv'
errors_path = OUTPUT_DIR / 'eml_run_errors.csv'
excel_path = OUTPUT_DIR / 'eml_framework_outputs.xlsx'

all_metrics_df.to_csv(all_metrics_path, index=False)
dataset_summary_df.to_csv(summary_path, index=False)
all_node_scores_df.to_csv(node_scores_path, index=False)
run_errors_df.to_csv(errors_path, index=False)

with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
    all_metrics_df.to_excel(writer, index=False, sheet_name='MetricsAllBeta')
    dataset_summary_df.to_excel(writer, index=False, sheet_name='DatasetSummary')
    all_node_scores_df.to_excel(writer, index=False, sheet_name='NodeScoresAllBeta')
    run_errors_df.to_excel(writer, index=False, sheet_name='RunErrors')

print('Saved:')
print('-', all_metrics_path)
print('-', summary_path)
print('-', node_scores_path)
print('-', errors_path)
print('-', excel_path)

# Display summary
if len(dataset_summary_df) > 0:
    display(dataset_summary_df.sort_values('tau_mean', ascending=False).reset_index(drop=True))
else:
    print('No summary available.')

# Plot only EML mean Kendall tau across datasets
if len(dataset_summary_df) > 0:
    plot_df = dataset_summary_df[['dataset', 'tau_mean']].copy().sort_values('tau_mean', ascending=True)
    plt.figure(figsize=(12, max(4, 0.6 * len(plot_df))))
    plt.barh(plot_df['dataset'], plot_df['tau_mean'])
    plt.xlabel('Mean Kendall tau')
    plt.ylabel('Dataset')
    plt.title('EML mean Kendall tau across datasets')
    plt.tight_layout()
    fig_path = FIGURES_DIR / 'eml_tau_mean_across_datasets.png'
    plt.savefig(fig_path, dpi=150)
    plt.show()
    print('Saved figure:', fig_path)
else:
    print('No summary available for plotting.')


from pathlib import Path
import shutil

# مسیر پوشه‌ای که می‌خواهی zip شود
src_dir = Path("results/eml_framework_outputs")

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

