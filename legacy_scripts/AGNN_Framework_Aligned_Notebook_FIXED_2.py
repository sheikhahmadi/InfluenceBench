# Optional installs if needed
# Jupyter-only: !pip install openpyxl scipy networkx matplotlib pandas torch -q

import os
import time
import random
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import networkx as nx
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import json

# ------------------------------------------------------------
# Config
# ------------------------------------------------------------
SEED = 17
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PROJECT_ROOT = Path("/home/ec2-user/SageMaker/BenchmarkPaper")
DATASET_DIR = PROJECT_ROOT / "datasets"
AGNN_ZIP = PROJECT_ROOT / "AGNN-main.zip"
EXTRACT_DIR = PROJECT_ROOT / "agnn_src_framework"
OUTPUT_DIR = PROJECT_ROOT / "agnn_framework_outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

BA_GAE_EPOCHS = 500
DATASET_GAE_EPOCHS = 300
CGNN_EPOCHS = 3000
GAE_LR = 0.01
CGNN_LR = 0.001
WEIGHT_DECAY = 5e-4
EARLY_PATIENCE = 100

MAX_DATASETS = None
SAVE_EXECUTED_PREVIEW = True

TRUE_BETA_VALUES = [0.01, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]

print("DEVICE =", DEVICE)
print("PROJECT_ROOT =", PROJECT_ROOT)
print("DATASET_DIR exists =", DATASET_DIR.exists())
print("AGNN_ZIP exists =", AGNN_ZIP.exists())
print("OUTPUT_DIR =", OUTPUT_DIR)
print("EXTRACT_DIR =", EXTRACT_DIR)

# ------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------
def reset_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

reset_seed(SEED)

# ------------------------------------------------------------
# Extract AGNN assets (robust)
# ------------------------------------------------------------
EXTRACT_DIR = Path(EXTRACT_DIR)
EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(AGNN_ZIP, "r") as zf:
    zf.extractall(EXTRACT_DIR)

# Locate BA adjacency file anywhere under the extracted tree
adj_candidates = sorted(EXTRACT_DIR.rglob("adj_BA.npy"))
assert adj_candidates, f"adj_BA.npy not found under {EXTRACT_DIR}"

adj_path = adj_candidates[0]
agnn_root = adj_path.parent

# Locate BA label file, supporting both spellings used in repos
label_candidates = sorted(agnn_root.rglob("lable_BA_1000_4.npy"))
if not label_candidates:
    label_candidates = sorted(agnn_root.rglob("label_BA_1000_4.npy"))
if not label_candidates:
    label_candidates = sorted(EXTRACT_DIR.rglob("lable_BA_1000_4.npy"))
if not label_candidates:
    label_candidates = sorted(EXTRACT_DIR.rglob("label_BA_1000_4.npy"))

assert label_candidates, f"label/lable_BA_1000_4.npy not found under {EXTRACT_DIR}"
label_path = label_candidates[0]

print("agnn_root  :", agnn_root)
print("adj_path   :", adj_path)
print("label_path :", label_path)

# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------
def normalize_adj(mx):
    rowsum = np.array(mx.sum(1))
    r_inv_sqrt = np.power(rowsum, -0.5).flatten()
    r_inv_sqrt[np.isinf(r_inv_sqrt)] = 0.0
    r_mat_inv_sqrt = sp.diags(r_inv_sqrt)
    return mx.dot(r_mat_inv_sqrt).transpose().dot(r_mat_inv_sqrt)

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

def detect_sir_sheet(xls):
    for s in ["SIR", "sir", "Sir"]:
        if s in xls.sheet_names:
            return s
    return None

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

def compute_beta_threshold_from_adj(adj_np):
    degree = adj_np.sum(axis=1)
    avg1 = degree.mean()
    avg2 = np.mean(degree * degree)
    denom = avg2 - avg1
    if denom <= 0:
        return np.nan
    return float(avg1 / denom)

def load_excel_graph_and_sir(filepath):
    xls = pd.ExcelFile(filepath)

    edge_sheet = detect_edge_sheet(xls)
    df_edges = pd.read_excel(filepath, sheet_name=edge_sheet)
    src_col, dst_col = detect_src_dst_cols(df_edges)

    G = nx.Graph()
    for _, row in df_edges.iterrows():
        u = canonicalize_node_id(row[src_col]) if src_col in row else None
        v = canonicalize_node_id(row[dst_col]) if dst_col in row else None
        if u is None or v is None or u == v:
            continue
        G.add_edge(u, v)
    G.remove_edges_from(nx.selfloop_edges(G))

    sir_sheet = detect_sir_sheet(xls)
    if sir_sheet is None:
        raise ValueError(f"{filepath.name}: no SIR sheet found")

    df_sir = pd.read_excel(filepath, sheet_name=sir_sheet)
    node_col = detect_node_col(df_sir)
    df_sir[node_col] = df_sir[node_col].map(canonicalize_node_id)

    beta_cols = [c for c in df_sir.columns if c != node_col]
    sir_by_beta = {}
    for c in beta_cols:
        tmp = df_sir[[node_col, c]].dropna()
        sir_by_beta[c] = dict(zip(tmp[node_col].astype(str), tmp[c].astype(float)))

    meta = {
        "edge_sheet": edge_sheet,
        "src_col": src_col,
        "dst_col": dst_col,
        "sir_sheet": sir_sheet,
        "node_col": node_col,
        "beta_cols": beta_cols,
    }
    return G, sir_by_beta, beta_cols, meta

def graph_to_adj_tensor_with_node_map(G):
    nodes = sorted(list(G.nodes()), key=lambda x: (len(str(x)), str(x)))
    idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    adj = np.zeros((n, n), dtype=np.float32)
    for u, v in G.edges():
        i, j = idx[u], idx[v]
        adj[i, j] = 1.0
        adj[j, i] = 1.0
    return torch.tensor(adj, dtype=torch.float32), nodes, idx

# ------------------------------------------------------------
# AGNN model definitions
# ------------------------------------------------------------
class GNNLayer(nn.Module):
    def __init__(self, input_feature, output_feature):
        super().__init__()
        self.w = nn.Parameter(torch.empty(size=(input_feature, output_feature)))
        self.reset_parameters()

    def reset_parameters(self):
        for param in self.parameters():
            nn.init.xavier_uniform_(param)

    def forward(self, x, adj):
        adj_sp = sp.csr_matrix(adj.detach().cpu().numpy())
        adj_norm = torch.tensor(
            normalize_adj(adj_sp + sp.eye(adj.shape[0])).todense(),
            dtype=torch.float32,
            device=x.device,
        )
        x = torch.mm(adj_norm, x)
        x = torch.mm(x, self.w)
        x = torch.relu(x)
        return x

class GAE(nn.Module):
    def __init__(self, n_total_features, n_latent):
        super().__init__()
        self.conv1 = GNNLayer(n_total_features, 256)
        self.conv3 = GNNLayer(256, n_latent)
        self.fc1 = nn.Linear(n_latent, 256)
        self.fc2 = nn.Linear(256, 1)

    def forward(self, x, adj):
        x = self.conv1(x, adj)
        x = self.conv3(x, adj)
        A = self.fc1(x)
        A = self.fc2(A)
        return x, A

class CGNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer2 = GNNLayer(48, 6)
        self.layer3 = GNNLayer(6, 12)
        self.fc = nn.Linear(12, 1)

    def forward(self, x, adj, return_logits=False):
        x = self.layer2(x, adj)
        x = self.layer3(x, adj)
        logits = self.fc(x.view(x.size(0), -1)).flatten()
        if return_logits:
            return logits
        return logits

DEFAULT_EPS = 1e-4
PADDED_Y_VALUE = -1

def listMLE(y_pred, y_true, eps=DEFAULT_EPS, padded_value_indicator=PADDED_Y_VALUE):
    y_pred = y_pred.view(1, -1)
    y_true = y_true.view(1, -1)
    random_indices = torch.arange(y_pred.shape[-1], device=y_pred.device)
    y_pred_shuffled = y_pred[:, random_indices]
    y_true_shuffled = y_true[:, random_indices]
    y_true_sorted, indices = y_true_shuffled.sort(descending=True, dim=-1)
    mask = y_true_sorted == padded_value_indicator
    preds_sorted_by_true = torch.gather(y_pred_shuffled, dim=1, index=indices)
    preds_sorted_by_true[mask] = float("-inf")
    max_pred_values, _ = preds_sorted_by_true.max(dim=1, keepdim=True)
    preds_sorted_by_true_minus_max = preds_sorted_by_true - max_pred_values
    cumsums = torch.cumsum(preds_sorted_by_true_minus_max.exp().flip(dims=[1]), dim=1).flip(dims=[1])
    observation_loss = torch.log(cumsums + eps) - preds_sorted_by_true_minus_max
    observation_loss[mask] = 0.0
    return torch.mean(torch.sum(observation_loss, dim=1))

# ------------------------------------------------------------
# Training helpers
# ------------------------------------------------------------
def train_gae_on_adj(adj_tensor, epochs, lr=GAE_LR, weight_decay=WEIGHT_DECAY, patience=EARLY_PATIENCE, seed=SEED, verbose=True):
    reset_seed(seed)
    adj_tensor = adj_tensor.to(DEVICE)
    n = adj_tensor.shape[0]
    model = GAE(n_total_features=n, n_latent=48).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    identity = torch.eye(n, dtype=torch.float32, device=DEVICE)
    target_degree = adj_tensor.sum(dim=1).reshape(-1, 1)

    loss_values = []
    best = float("inf")
    best_state = None
    bad_counter = 0
    start = time.time()

    for epoch in range(epochs):
        model.train()
        _, A = model(identity, adj_tensor)
        loss = torch.norm(A - target_degree, p="fro")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        cur = float(loss.detach().cpu())
        loss_values.append(cur)

        if cur < best:
            best = cur
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_counter = 0
        else:
            bad_counter += 1

        if verbose and (epoch == 0 or (epoch + 1) % 50 == 0 or epoch == epochs - 1):
            print(f"GAE epoch {epoch+1:4d} | loss={cur:.6f}")

        if bad_counter >= patience:
            if verbose:
                print(f"GAE early stop at epoch {epoch+1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        node_feature, _ = model(identity, adj_tensor)

    elapsed = time.time() - start
    return model, node_feature.detach().cpu(), loss_values, elapsed

def train_cgnn(node_feature, adj_tensor, labels, epochs=CGNN_EPOCHS, lr=CGNN_LR, weight_decay=WEIGHT_DECAY, patience=EARLY_PATIENCE, seed=SEED, verbose=True):
    reset_seed(seed)
    model = CGNN().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    x = node_feature.to(DEVICE).float()
    adj = adj_tensor.to(DEVICE).float()
    y = labels.to(DEVICE).float()

    best = float("inf")
    best_state = None
    bad_counter = 0
    train_losses = []
    mse_losses = []
    start = time.time()

    for epoch in range(epochs):
        model.train()
        out = model(x, adj, return_logits=True)
        loss_train = listMLE(out, y)
        optimizer.zero_grad()
        loss_train.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            out_eval = model(x, adj, return_logits=True)
            loss_val = torch.nn.functional.mse_loss(out_eval, y)

        train_cur = float(loss_train.detach().cpu())
        val_cur = float(loss_val.detach().cpu())
        train_losses.append(train_cur)
        mse_losses.append(val_cur)

        if train_cur < best:
            best = train_cur
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_counter = 0
        else:
            bad_counter += 1

        if verbose and (epoch == 0 or (epoch + 1) % 100 == 0 or epoch == epochs - 1):
            print(f"CGNN epoch {epoch+1:4d} | listMLE={train_cur:.6f} | mse={val_cur:.6f}")

        if bad_counter >= patience:
            if verbose:
                print(f"CGNN early stop at epoch {epoch+1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    elapsed = time.time() - start
    return model, train_losses, mse_losses, elapsed

def predict_scores(model, node_feature, adj_tensor, node_names):
    model.eval()
    with torch.no_grad():
        out = model(node_feature.to(DEVICE).float(), adj_tensor.to(DEVICE).float(), return_logits=True)
        out = out.detach().cpu().numpy().reshape(-1)
    return {node_names[i]: float(out[i]) for i in range(len(node_names))}

# ------------------------------------------------------------
# Load BA assets and train BA-side AGNN once
# ------------------------------------------------------------
adj_BA_np = np.load(adj_path)
label_BA_np = np.load(label_path)

adj_BA = torch.tensor(adj_BA_np, dtype=torch.float32)
label_BA_t = torch.tensor(label_BA_np, dtype=torch.float32)

print("adj_BA shape:", tuple(adj_BA.shape))
print("label_BA shape:", tuple(label_BA_t.shape))

print("Training BA GAE...")
ba_gae_model, node_feature_BA, ba_gae_losses, ba_gae_time = train_gae_on_adj(
    adj_BA,
    epochs=BA_GAE_EPOCHS,
    lr=GAE_LR,
    weight_decay=WEIGHT_DECAY,
    verbose=True,
)

print("Training BA CGNN...")
agnn_model, cgnn_listmle_losses, cgnn_mse_losses, cgnn_time = train_cgnn(
    node_feature_BA,
    adj_BA,
    label_BA_t,
    epochs=CGNN_EPOCHS,
    lr=CGNN_LR,
    weight_decay=WEIGHT_DECAY,
    verbose=True,
)

print(f"BA GAE time : {ba_gae_time:.2f}s")
print(f"BA CGNN time: {cgnn_time:.2f}s")

# ------------------------------------------------------------
# Save BA-side training curves
# ------------------------------------------------------------
needed = ["ba_gae_losses", "cgnn_listmle_losses", "cgnn_mse_losses"]
missing = [v for v in needed if v not in globals()]
assert not missing, f"Run BA training cell first. Missing: {missing}"

fig, ax = plt.subplots(1, 2, figsize=(12, 4))

ax[0].plot(ba_gae_losses)
ax[0].set_title("BA GAE loss")
ax[0].set_xlabel("epoch")
ax[0].set_ylabel("fro loss")
ax[0].set_yscale("log")

ax[1].plot(cgnn_listmle_losses, label="ListMLE")
ax[1].plot(cgnn_mse_losses, label="MSE")
ax[1].set_title("BA CGNN training")
ax[1].set_xlabel("epoch")
ax[1].set_ylabel("loss")
ax[1].set_yscale("log")
ax[1].legend()

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "agnn_training_curves.png", dpi=150)
plt.show()

# ------------------------------------------------------------
# Dataset discovery
# ------------------------------------------------------------
all_files = sorted(DATASET_DIR.glob("*.xlsx"))
if MAX_DATASETS is not None:
    all_files = all_files[:MAX_DATASETS]

print("Found datasets:", len(all_files))
for p in all_files:
    print("-", p.name)

# ------------------------------------------------------------
# Dataset discovery
# ------------------------------------------------------------
all_files = sorted(DATASET_DIR.glob("*.xlsx"))
if MAX_DATASETS is not None:
    all_files = all_files[:MAX_DATASETS]

print("Found datasets:", len(all_files))
for p in all_files:
    print("-", p.name)

# ------------------------------------------------------------
# Framework-aligned AGNN inference on all datasets
# ------------------------------------------------------------
node_score_rows = []
dataset_meta_rows = []
dataset_debug_previews = {}

for fp in all_files:
    print("=" * 100)
    print("Dataset:", fp.name)

    G, sir_by_beta, beta_cols, load_meta = load_excel_graph_and_sir(fp)
    adj_tensor, node_names, node_to_idx = graph_to_adj_tensor_with_node_map(G)

    print(f"Nodes={G.number_of_nodes()}, Edges={G.number_of_edges()}, Betas={len(beta_cols)}")

    beta_th = compute_beta_threshold_from_adj(adj_tensor.numpy())

    gae_model, node_feature_ds, ds_gae_losses, ds_gae_time = train_gae_on_adj(
        adj_tensor,
        epochs=DATASET_GAE_EPOCHS,
        verbose=False,
    )

    infer_start = time.time()
    pred_score_dict = predict_scores(agnn_model, node_feature_ds, adj_tensor, node_names)
    infer_time = time.time() - infer_start

    score_values = np.array(list(pred_score_dict.values()), dtype=float)
    score_rank = pd.Series(score_values).rank(method="average", ascending=False).astype(float).tolist()

    node_score_df = pd.DataFrame({
        "dataset": fp.stem,
        "method": "agnn",
        "node_id": node_names,
        "agnn_score": [pred_score_dict[n] for n in node_names],
        "score_rank_desc": score_rank,
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "dataset_gae_time_sec": ds_gae_time,
        "score_infer_time_sec": infer_time,
        "beta_th_est": beta_th,
    })

    node_score_rows.append(node_score_df)

    dataset_meta_rows.append({
        "dataset": fp.stem,
        "method": "agnn",
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "n_betas": len(beta_cols),
        "beta_cols": json.dumps(beta_cols),
        "beta_values": json.dumps([beta_label_to_value(b) for b in beta_cols]),
        "beta_th_est": beta_th,
        "dataset_gae_time_sec": ds_gae_time,
        "score_infer_time_sec": infer_time,
        "agnn_unique_scores": int(len(np.unique(np.round(score_values, 12)))),
        "edge_sheet": load_meta["edge_sheet"],
        "src_col": str(load_meta["src_col"]),
        "dst_col": str(load_meta["dst_col"]),
        "sir_sheet": load_meta["sir_sheet"],
        "node_col": load_meta["node_col"],
    })

    if SAVE_EXECUTED_PREVIEW:
        dataset_debug_previews[fp.stem] = node_score_df.sort_values("agnn_score", ascending=False).head(10)

    print("Top AGNN nodes:")
    print(node_score_df.sort_values("agnn_score", ascending=False)[["node_id", "agnn_score"]].head(10).to_string(index=False))

# ------------------------------------------------------------
# Save framework-friendly outputs
# ------------------------------------------------------------
all_node_scores_df = pd.concat(node_score_rows, ignore_index=True) if node_score_rows else pd.DataFrame()
dataset_meta_df = pd.DataFrame(dataset_meta_rows)

workbook_path = OUTPUT_DIR / "agnn_framework_outputs.xlsx"
csv_scores_path = OUTPUT_DIR / "agnn_node_scores.csv"
csv_meta_path = OUTPUT_DIR / "agnn_dataset_meta.csv"

with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
    all_node_scores_df.to_excel(writer, sheet_name="AllNodeScores", index=False)
    dataset_meta_df.to_excel(writer, sheet_name="DatasetMeta", index=False)

all_node_scores_df.to_csv(csv_scores_path, index=False)
dataset_meta_df.to_csv(csv_meta_path, index=False)

print("Saved:")
print(workbook_path)
print(csv_scores_path)
print(csv_meta_path)
print(OUTPUT_DIR / "agnn_training_curves.png")

# ------------------------------------------------------------
# Preview
# ------------------------------------------------------------
display(dataset_meta_df.head())

if len(all_node_scores_df) > 0:
    display(all_node_scores_df.head())

if SAVE_EXECUTED_PREVIEW and len(dataset_debug_previews) > 0:
    first_key = sorted(dataset_debug_previews.keys())[0]
    print("Preview top nodes for:", first_key)
    display(dataset_debug_previews[first_key])