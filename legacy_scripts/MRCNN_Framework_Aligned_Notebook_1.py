# Jupyter-only: !pip install openpyxl python-louvain tqdm -q

from pathlib import Path
import os
import json
import time
import zipfile
import warnings
import random

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import community.community_louvain as community_louvain

# ------------------------------------------------------------
# Config
# ------------------------------------------------------------
SEED = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PROJECT_ROOT = Path("/home/ec2-user/SageMaker/BenchmarkPaper")
DATASET_DIR = PROJECT_ROOT / "datasets"
PROJECT_ZIP = PROJECT_ROOT / "Multi-channel-RCNN-main.zip"
EXTRACT_DIR = PROJECT_ROOT / "mrcnn_src_framework"
OUTPUT_DIR = PROJECT_ROOT / "mrcnn_framework_outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_GRAPH_NAME = "Train_1000_4.txt"
TRAIN_LABEL_CSV = "BA_1000_4.csv"

L2 = 28
BATCH_SIZE = 32
NUM_EPOCHS = 500
LR = 1e-3
MAX_DATASETS = None
TRUE_BETA_VALUES = [0.01, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]

print("DEVICE =", DEVICE)
print("PROJECT_ROOT =", PROJECT_ROOT)
print("DATASET_DIR exists =", DATASET_DIR.exists())
print("PROJECT_ZIP exists =", PROJECT_ZIP.exists())

# ------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------
def setup_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

setup_seed(SEED)

# ------------------------------------------------------------
# Extract source repo
# ------------------------------------------------------------
with zipfile.ZipFile(PROJECT_ZIP, "r") as zf:
    zf.extractall(EXTRACT_DIR)

repo_root_candidates = sorted(EXTRACT_DIR.glob("Multi-channel-RCNN-main*"))
assert len(repo_root_candidates) > 0, "Could not find extracted Multi-channel-RCNN project directory."
REPO_ROOT = repo_root_candidates[0]

train_graph_path = REPO_ROOT / "Networks" / "training" / TRAIN_GRAPH_NAME
train_label_path = REPO_ROOT / "SIR results" / "Train_1000_4" / TRAIN_LABEL_CSV

assert train_graph_path.exists(), train_graph_path
assert train_label_path.exists(), train_label_path

print("REPO_ROOT =", REPO_ROOT)
print("train_graph_path =", train_graph_path)
print("train_label_path =", train_label_path)

# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------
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

def load_graph_txt(path):
    G = nx.read_edgelist(path, create_using=nx.Graph())
    G.remove_edges_from(nx.selfloop_edges(G))
    return G

def load_training_label_csv(path):
    df = pd.read_csv(path)
    node_col = "Node" if "Node" in df.columns else df.columns[0]
    value_col = "SIR" if "SIR" in df.columns else df.columns[1]
    df[node_col] = df[node_col].map(canonicalize_node_id)
    return dict(zip(df[node_col].astype(str), df[value_col].astype(float)))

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

    meta = {
        "edge_sheet": edge_sheet,
        "src_col": src_col,
        "dst_col": dst_col,
        "sir_sheet": sir_sheet,
        "node_col": node_col,
        "beta_cols": beta_cols,
    }
    return G, beta_cols, meta

# ------------------------------------------------------------
# Core functions from M-RCNN
# ------------------------------------------------------------
def generate_subgraph(G, node_list):
    G_sub = nx.Graph()
    L = len(node_list)
    encode = dict(zip(node_list, list(range(L))))
    subgraph = nx.subgraph(G, node_list)
    new_edges = [(encode[u], encode[v]) for u, v in subgraph.edges()]
    G_sub.add_edges_from(new_edges)
    A = np.zeros((L, L), dtype=float)
    for i in range(L):
        for j in range(L):
            if i != j and G_sub.has_edge(i, j):
                A[i, j] = 1.0
    return G_sub, A

def neighbor_degree(G):
    deg = dict(G.degree())
    nd = {}
    for node in G.nodes():
        nd[node] = sum(deg[n] for n in G.adj[node])
    return nd

def Louvain(G):
    partition = community_louvain.best_partition(G)
    community_name = set(partition.values())
    community_dic = {c: [n for n, p in partition.items() if p == c] for c in community_name}
    com_num = {}
    com_size = {}
    for node in G.nodes():
        com_size[node] = len(community_dic[partition[node]])
        com_set = {partition[node]}
        for nei in G.adj[node]:
            com_set.add(partition[nei])
        com_num[node] = len(com_set)
    return community_dic, com_num, com_size, partition

def transform1(A, degree_list, com_list, shell_list):
    B1 = A.copy(); B2 = A.copy(); B3 = A.copy()
    if len(degree_list) > 1:
        B1[0, 1:] = B1[0, 1:] * np.array(degree_list[1:])
        B1[1:, 0] = B1[1:, 0] * np.array(degree_list[1:])
        B2[0, 1:] = B2[0, 1:] * np.array(com_list[1:])
        B2[1:, 0] = B2[1:, 0] * np.array(com_list[1:])
        B3[0, 1:] = B3[0, 1:] * np.array(shell_list[1:])
        B3[1:, 0] = B3[1:, 0] * np.array(shell_list[1:])
    for i in range(len(degree_list)):
        B1[i, i] = degree_list[i]
        B2[i, i] = com_list[i]
        B3[i, i] = shell_list[i]
    B = torch.zeros((3, A.shape[0], A.shape[0]), dtype=torch.float32)
    B[0, :, :] = torch.from_numpy(B1).float()
    B[1, :, :] = torch.from_numpy(B2).float()
    B[2, :, :] = torch.from_numpy(B3).float()
    return B

def build_mrcnn_embeddings(G, L, com_num):
    data_dict = {}
    k_shell = dict(nx.core_number(G))
    nd = neighbor_degree(G)
    for node in G.nodes():
        subset = [node]
        one_order = list(G.adj[node])
        one_degree = dict(G.degree(one_order))

        if len(one_order) >= L - 1:
            selected_com = [com_num[node]]
            selected_shell = [k_shell[node]]
            selected_nd = [nd[node]]
            selected_nei = [i for i, j in sorted(one_degree.items(), key=lambda x: x[1], reverse=True)]
            for nei in selected_nei:
                if nei not in subset and len(subset) < L:
                    subset.append(nei)
                    selected_com.append(com_num[nei])
                    selected_shell.append(k_shell[nei])
                    selected_nd.append(nd[nei])
            _, A = generate_subgraph(G, subset)
            data_dict[node] = transform1(A, selected_nd, selected_com, selected_shell)

        elif 0 < len(one_order) < L - 1:
            selected_com = [com_num[node]]
            selected_shell = [k_shell[node]]
            selected_nd = [nd[node]]
            selected_nei = [i for i, j in sorted(one_degree.items(), key=lambda x: x[1], reverse=True)]
            gap = (L - 1) - len(selected_nei)
            high_nei = set(selected_nei)
            neis = selected_nei
            count = 0
            while True:
                if count == 50:
                    break
                new_order = set()
                for nei in neis:
                    for each in G.adj[nei]:
                        if each != node and each not in high_nei:
                            new_order.add(each)
                new_order_list = list(new_order)
                degree_new = dict(G.degree(new_order_list))
                new_selected_nei = [i for i, j in sorted(degree_new.items(), key=lambda x: x[1], reverse=True)]
                if len(new_selected_nei) >= gap:
                    selected_nei.extend(new_selected_nei[:gap])
                    break
                else:
                    for new in new_selected_nei:
                        selected_nei.append(new)
                        gap -= 1
                    neis = new_order_list
                    high_nei.update(neis)
                count += 1

            for neii in selected_nei:
                if neii not in subset:
                    subset.append(neii)
                    selected_com.append(com_num[neii])
                    selected_shell.append(k_shell[neii])
                    selected_nd.append(nd[neii])
            _, A = generate_subgraph(G, subset)
            B = transform1(A, selected_nd, selected_com, selected_shell)
            if len(subset) == L:
                data_dict[node] = B
            else:
                B_pad = torch.zeros((3, L, L), dtype=torch.float32)
                B_pad[:, :B.shape[1], :B.shape[2]] = B
                data_dict[node] = B_pad
        else:
            data_dict[node] = torch.zeros((3, L, L), dtype=torch.float32)
    return data_dict

# ------------------------------------------------------------
# Model and loaders
# ------------------------------------------------------------
class CNN1(nn.Module):
    def __init__(self, L):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=5, stride=1, padding=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, stride=1, padding=2)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.fc = nn.Linear(32 * int(L / 4) * int(L / 4), 1)

    def forward(self, x):
        x = x.float()
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = x.reshape(x.shape[0], -1)
        return self.fc(x)

def get_loader_3ch(data_dict, label_dict, L, batch_size=32):
    keys = [k for k in data_dict.keys() if k in label_dict]
    X = torch.empty((len(keys), 3, L, L), dtype=torch.float32)
    y = torch.empty((len(keys), 1), dtype=torch.float32)
    for i, k in enumerate(keys):
        X[i, :, :, :] = data_dict[k]
        y[i, 0] = float(label_dict[k])
    return DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True), keys

def train_model(loader, model, num_epochs=500, lr=1e-3):
    model = model.to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    history = []
    start = time.time()
    for epoch in range(num_epochs):
        model.train()
        running = []
        for data, targets in loader:
            data = data.to(DEVICE)
            targets = targets.to(DEVICE)
            pred = model(data)
            loss = criterion(pred, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running.append(loss.item())
        history.append(float(np.mean(running)) if len(running) > 0 else np.nan)
        if epoch == 0 or (epoch + 1) % 50 == 0 or epoch == num_epochs - 1:
            print(f"epoch {epoch+1:4d} | mse={history[-1]:.6f}")
    elapsed = time.time() - start
    return model, history, elapsed

def model_predict_scores_3ch(G, L, com_num, model):
    nodes = list(G.nodes())
    data = build_mrcnn_embeddings(G, L, com_num)
    X = torch.empty((len(nodes), 3, L, L), dtype=torch.float32)
    for i, n in enumerate(nodes):
        X[i, :, :, :] = data[n]
    model.eval()
    with torch.no_grad():
        pred = model(X.to(DEVICE)).detach().cpu().numpy().reshape(-1)
    return {str(nodes[i]): float(pred[i]) for i in range(len(nodes))}

# ------------------------------------------------------------
# Train M-RCNN on BA source graph
# ------------------------------------------------------------
BA_train = load_graph_txt(train_graph_path)
BA_train = nx.relabel_nodes(BA_train, {n: canonicalize_node_id(n) for n in BA_train.nodes()})
BA_train.remove_edges_from(nx.selfloop_edges(BA_train))
BA_train_label = load_training_label_csv(train_label_path)

print("BA_train:", BA_train.number_of_nodes(), "nodes,", BA_train.number_of_edges(), "edges")
print("Training labels:", len(BA_train_label))

_, BA_train_com_num, _, _ = Louvain(BA_train)
BA_mrcnn = build_mrcnn_embeddings(BA_train, L2, BA_train_com_num)
mrcnn_loader, train_keys = get_loader_3ch(BA_mrcnn, BA_train_label, L2, BATCH_SIZE)

print("Training overlap:", len(train_keys))
mrcnn_model = CNN1(L2)

mrcnn_model, mrcnn_loss, train_time_sec = train_model(
    mrcnn_loader,
    mrcnn_model,
    num_epochs=NUM_EPOCHS,
    lr=LR,
)

print(f"Training time: {train_time_sec:.2f}s")

# ------------------------------------------------------------
# Save training curve
# ------------------------------------------------------------
plt.figure(figsize=(7, 4))
plt.plot(mrcnn_loss)
plt.xlabel("epoch")
plt.ylabel("MSE loss")
plt.yscale("log")
plt.title("M-RCNN training loss")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "mrcnn_training_curves.png", dpi=150)
plt.show()

# ------------------------------------------------------------
# Dataset discovery
# ------------------------------------------------------------
excel_files = sorted(DATASET_DIR.glob("*.xlsx"))
if MAX_DATASETS is not None:
    excel_files = excel_files[:MAX_DATASETS]

print("Found", len(excel_files), "Excel datasets")
for p in excel_files:
    print("-", p.name)

# ------------------------------------------------------------
# Framework-aligned M-RCNN inference
# ------------------------------------------------------------
node_score_rows = []
dataset_meta_rows = []
dataset_debug_previews = {}

for fp in excel_files:
    print("=" * 100)
    print("Dataset:", fp.name)

    G, beta_cols, load_meta = load_excel_graph_and_sir(fp)
    print(f"Nodes={G.number_of_nodes()}, Edges={G.number_of_edges()}, Betas={len(beta_cols)}")

    community_start = time.time()
    _, com_num, _, _ = Louvain(G)
    community_time_sec = time.time() - community_start

    infer_start = time.time()
    pred_score_dict = model_predict_scores_3ch(G, L2, com_num, mrcnn_model)
    infer_time_sec = time.time() - infer_start

    nodes_sorted = list(pred_score_dict.keys())
    score_values = np.array([pred_score_dict[n] for n in nodes_sorted], dtype=float)
    score_rank = pd.Series(score_values).rank(method="average", ascending=False).astype(float).tolist()

    node_score_df = pd.DataFrame({
        "dataset": fp.stem,
        "method": "mrcnn",
        "node_id": nodes_sorted,
        "mrcnn_score": score_values,
        "score_rank_desc": score_rank,
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "community_time_sec": community_time_sec,
        "score_infer_time_sec": infer_time_sec,
    })
    node_score_rows.append(node_score_df)

    dataset_meta_rows.append({
        "dataset": fp.stem,
        "method": "mrcnn",
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "n_betas": len(beta_cols),
        "beta_cols": json.dumps(beta_cols),
        "beta_values": json.dumps([beta_label_to_value(b) for b in beta_cols]),
        "community_time_sec": community_time_sec,
        "score_infer_time_sec": infer_time_sec,
        "mrcnn_unique_scores": int(len(np.unique(np.round(score_values, 12)))),
        "L2": L2,
        "train_epochs": NUM_EPOCHS,
        "train_batch_size": BATCH_SIZE,
        "train_lr": LR,
        "train_time_sec": train_time_sec,
        "edge_sheet": load_meta["edge_sheet"],
        "src_col": str(load_meta["src_col"]),
        "dst_col": str(load_meta["dst_col"]),
        "sir_sheet": load_meta["sir_sheet"],
        "node_col": load_meta["node_col"],
    })

    dataset_debug_previews[fp.stem] = node_score_df.sort_values("mrcnn_score", ascending=False).head(10)

    print("Top M-RCNN nodes:")
    print(node_score_df.sort_values("mrcnn_score", ascending=False)[["node_id", "mrcnn_score"]].head(10).to_string(index=False))

# ------------------------------------------------------------
# Save framework-friendly outputs
# ------------------------------------------------------------
all_node_scores_df = pd.concat(node_score_rows, ignore_index=True) if node_score_rows else pd.DataFrame()
dataset_meta_df = pd.DataFrame(dataset_meta_rows)

workbook_path = OUTPUT_DIR / "mrcnn_framework_outputs.xlsx"
csv_scores_path = OUTPUT_DIR / "mrcnn_node_scores.csv"
csv_meta_path = OUTPUT_DIR / "mrcnn_dataset_meta.csv"

with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
    all_node_scores_df.to_excel(writer, sheet_name="AllNodeScores", index=False)
    dataset_meta_df.to_excel(writer, sheet_name="DatasetMeta", index=False)

all_node_scores_df.to_csv(csv_scores_path, index=False)
dataset_meta_df.to_csv(csv_meta_path, index=False)

print("Saved:")
print(workbook_path)
print(csv_scores_path)
print(csv_meta_path)
print(OUTPUT_DIR / "mrcnn_training_curves.png")

# ------------------------------------------------------------
# Preview
# ------------------------------------------------------------
display(dataset_meta_df.head())

if len(all_node_scores_df) > 0:
    display(all_node_scores_df.head())

if len(dataset_debug_previews) > 0:
    first_key = sorted(dataset_debug_previews.keys())[0]
    print("Preview top nodes for:", first_key)
    display(dataset_debug_previews[first_key])