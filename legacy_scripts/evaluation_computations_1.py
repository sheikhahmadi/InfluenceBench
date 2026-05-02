# Jupyter-only: !pip install openpyxl

from pathlib import Path
import pandas as pd
import numpy as np
import networkx as nx
from scipy import stats
import json, time, warnings
warnings.filterwarnings('ignore')

# مسیرها
PROJECT_ROOT = Path('/home/ec2-user/SageMaker/BenchmarkPaper')
DATASET_DIR = PROJECT_ROOT / 'datasets'
OUTPUT_DIR = PROJECT_ROOT / 'evaluation_assets'
OUTPUT_DIR.mkdir(exist_ok=True)

# مسیرهای خروجی روش‌های یادگیری
MRCNN_SCORES = PROJECT_ROOT / 'results' / 'mrcnn_framework_outputs' / 'mrcnn_node_scores.csv'
AGNN_SCORES = PROJECT_ROOT / 'results' / 'agnn_framework_outputs' / 'agnn_node_scores.csv'
CNINI_SCORES = PROJECT_ROOT / 'results' / 'cnini_framework_outputs' / 'cnini_node_scores.csv'
EML_SCORES_DIR = PROJECT_ROOT / 'results' / 'eml_outputs' / 'scores'

# نتایج ساختاری موجود (شامل اسپیرمن/ژاکارد/مونوتونی)
STRUCT_METRICS_DIR = PROJECT_ROOT / 'results' / 'unified_benchmark_final' / 'metrics'

print('بررسی مسیرها:')
for name, path in [('datasets', DATASET_DIR), ('mrcnn', MRCNN_SCORES),
                    ('agnn', AGNN_SCORES), ('cnini', CNINI_SCORES),
                    ('eml_scores', EML_SCORES_DIR), ('struct_metrics', STRUCT_METRICS_DIR)]:
    print(f'  {name:16s}: {"✓" if path.exists() else "✗"} {path}')

def compute_structural_features(G, name):
    """محاسبه ویژگی‌های ساختاری یک گراف"""
    n = G.number_of_nodes()
    m = G.number_of_edges()
    density = nx.density(G)
    
    degrees = [d for _, d in G.degree()]
    avg_deg = np.mean(degrees)
    max_deg = max(degrees)
    deg_std = np.std(degrees)
    # degree heterogeneity: std/mean
    deg_hetero = deg_std / avg_deg if avg_deg > 0 else 0
    
    # clustering
    clustering = nx.average_clustering(G)
    
    # assortativity
    try:
        assort = nx.degree_assortativity_coefficient(G)
    except:
        assort = np.nan
    
    # k-core
    core_numbers = nx.core_number(G)
    max_core = max(core_numbers.values())
    
    # modularity (Louvain)
    try:
        import community as community_louvain
        partition = community_louvain.best_partition(G, random_state=42)
        modularity = community_louvain.modularity(partition, G)
        n_communities = len(set(partition.values()))
    except:
        modularity = np.nan
        n_communities = np.nan
    
    # diameter و ASP (نمونه‌گیری برای گراف‌های بزرگ)
    if n <= 5000:
        try:
            diameter = nx.diameter(G)
            asp = nx.average_shortest_path_length(G)
        except:
            diameter = np.nan
            asp = np.nan
    else:
        # نمونه‌گیری
        rng = np.random.RandomState(42)
        sample_nodes = rng.choice(list(G.nodes()), min(500, n), replace=False)
        asp_samples = []
        max_sp = 0
        for src in sample_nodes:
            lengths = nx.single_source_shortest_path_length(G, src)
            for tgt, length in lengths.items():
                if src != tgt:
                    asp_samples.append(length)
                    if length > max_sp:
                        max_sp = length
        asp = np.mean(asp_samples) if asp_samples else np.nan
        diameter = max_sp  # تقریبی
    
    return {
        'dataset': name, 'n_nodes': n, 'n_edges': m,
        'density': round(density, 6),
        'avg_degree': round(avg_deg, 2),
        'max_degree': max_deg,
        'degree_heterogeneity': round(deg_hetero, 4),
        'clustering_coeff': round(clustering, 4),
        'assortativity': round(assort, 4) if not np.isnan(assort) else np.nan,
        'diameter': diameter,
        'avg_shortest_path': round(asp, 4) if not np.isnan(asp) else np.nan,
        'max_kcore': max_core,
        'modularity': round(modularity, 4) if not np.isnan(modularity) else np.nan,
        'n_communities': n_communities,
    }

print('تابع آماده')

# محاسبه ویژگی‌های ساختاری برای همه دیتاست‌ها

excel_files = sorted(DATASET_DIR.glob('*_withSIR.xlsx'))
print(f'{len(excel_files)} دیتاست پیدا شد')

features_rows = []
for fp in excel_files:
    print(f'\n  پردازش {fp.stem}...')
    t0 = time.time()
    
    # خواندن گراف
    edge_df = pd.read_excel(fp, sheet_name='Sheet1')
    src_col = edge_df.columns[0]
    dst_col = edge_df.columns[1]
    G = nx.from_pandas_edgelist(edge_df, src_col, dst_col)
    G.remove_edges_from(nx.selfloop_edges(G))
    # بزرگترین مولفه همبند
    if not nx.is_connected(G):
        largest_cc = max(nx.connected_components(G), key=len)
        G = G.subgraph(largest_cc).copy()
    
    feat = compute_structural_features(G, fp.stem)
    features_rows.append(feat)
    elapsed = time.time() - t0
    print(f'    {feat["n_nodes"]} نود، {feat["n_edges"]} یال ({elapsed:.1f} ثانیه)')

features_df = pd.DataFrame(features_rows)
print(f'\nتمام: {len(features_df)} دیتاست')

# ذخیره جدول ۱
features_df.to_csv(OUTPUT_DIR / 'table1_structural_features.csv', index=False)
features_df.to_excel(OUTPUT_DIR / 'table1_structural_features.xlsx', index=False)
display(features_df)
print('ذخیره شد')

# پی‌سی‌ای و خوشه‌بندی (شکل ۱)
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# ویژگی‌ها برای پی‌سی‌ای
pca_cols = ['density', 'avg_degree', 'degree_heterogeneity',
            'clustering_coeff', 'assortativity', 'diameter',
            'avg_shortest_path', 'max_kcore', 'modularity']

X = features_df[pca_cols].fillna(0).values
X_scaled = StandardScaler().fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# خوشه‌بندی
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# نام‌گذاری خوشه‌ها
cluster_names = {}
for c in range(3):
    mask = clusters == c
    avg_density = features_df.loc[mask, 'density'].mean()
    avg_diam = features_df.loc[mask, 'diameter'].mean()
    if avg_density > 0.01:
        cluster_names[c] = 'Dense-Clustered'
    elif avg_diam > 15:
        cluster_names[c] = 'Sparse-Hierarchical'
    else:
        cluster_names[c] = 'Medium-PPI'

features_df['cluster'] = clusters
features_df['cluster_name'] = [cluster_names[c] for c in clusters]
features_df['pca1'] = X_pca[:, 0]
features_df['pca2'] = X_pca[:, 1]

# رسم
fig, ax = plt.subplots(1, 1, figsize=(10, 7))
colors = ['#2196F3', '#FF5722', '#4CAF50']
for c in range(3):
    mask = clusters == c
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], c=colors[c],
               s=120, label=cluster_names[c], edgecolors='white', linewidth=1.5, zorder=3)
    for idx in np.where(mask)[0]:
        name = features_df.iloc[idx]['dataset'].replace('_withSIR', '')
        ax.annotate(name, (X_pca[idx, 0], X_pca[idx, 1]),
                    fontsize=8, ha='center', va='bottom',
                    xytext=(0, 8), textcoords='offset points')

ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=12)
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=12)
ax.set_title('Structural Diversity of Benchmark Networks', fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'fig1_pca_structural_diversity.pdf', dpi=300, bbox_inches='tight')
plt.savefig(OUTPUT_DIR / 'fig1_pca_structural_diversity.png', dpi=200, bbox_inches='tight')
plt.show()
print('شکل ۱ ذخیره شد')

# ذخیره با خوشه‌ها
features_df.to_csv(OUTPUT_DIR / 'table1_with_clusters.csv', index=False)

# نمایش خوشه‌ها
for c in range(3):
    mask = features_df['cluster'] == c
    names = features_df.loc[mask, 'dataset'].apply(lambda x: x.replace('_withSIR', '')).tolist()
    print(f'  {cluster_names[c]}: {names}')

# توابع محاسبه معیارها

def compute_metrics(pred_scores, sir_scores, topk_frac=0.05):
    """
    محاسبه ۴ معیار برای یک جفت (امتیاز پیش‌بینی، امتیاز اس‌آی‌آر)
    """
    common = sorted(set(pred_scores) & set(sir_scores))
    if len(common) < 3:
        return None
    
    p = np.array([pred_scores[n] for n in common])
    s = np.array([sir_scores[n] for n in common])
    
    # تاو کندال
    tau, _ = stats.kendalltau(p, s)
    
    # اسپیرمن
    rho, _ = stats.spearmanr(p, s)
    
    # ژاکارد در بالای k درصد
    k = max(1, int(len(common) * topk_frac))
    top_pred = set(np.array(common)[np.argsort(p)[-k:]])
    top_sir = set(np.array(common)[np.argsort(s)[-k:]])
    jaccard = len(top_pred & top_sir) / len(top_pred | top_sir) if len(top_pred | top_sir) > 0 else 0
    
    # مونوتونی
    unique_p = len(set(np.round(p, 12)))
    n = len(p)
    if n <= 1:
        mono = 1.0
    else:
        mono = 1.0 - (n - unique_p) / (n - 1) if n > 1 else 1.0
        # تصحیح: مونوتونی بر اساس concordant pairs
        # استفاده از فرمول ساده‌تر: نسبت امتیازهای یکتا
        mono = unique_p / n
    
    return {
        'tau': float(tau) if not np.isnan(tau) else np.nan,
        'spearman': float(rho) if not np.isnan(rho) else np.nan,
        'jaccard_5pct': float(jaccard),
        'monotonicity': float(mono),
        'n_common': len(common),
    }

print('توابع آماده')

# بخش ب.۱: خواندن نتایج ساختاری (اسپیرمن/ژاکارد/مونوتونی از قبل محاسبه‌شده)

struct_all = []
if STRUCT_METRICS_DIR.exists():
    for csv_path in sorted(STRUCT_METRICS_DIR.glob('*.csv')):
        df = pd.read_csv(csv_path)
        struct_all.append(df)
    struct_metrics = pd.concat(struct_all, ignore_index=True) if struct_all else pd.DataFrame()
    print(f'نتایج ساختاری: {len(struct_metrics)} ردیف، {struct_metrics["method"].nunique()} روش')
    print(f'  ستون‌ها: {list(struct_metrics.columns)}')
else:
    struct_metrics = pd.DataFrame()
    print('پوشه metrics ساختاری پیدا نشد')

# بخش ب.۲: محاسبه معیارها برای روش‌های یادگیری

def compute_all_metrics_for_method(scores_csv, score_col, method_id, dataset_dir):
    """محاسبه تاو + اسپیرمن + ژاکارد + مونوتونی برای یک روش یادگیری"""
    scores_df = pd.read_csv(scores_csv, dtype={'node_id': str})
    all_rows = []
    
    for ds_name in sorted(scores_df['dataset'].unique()):
        ds_scores = scores_df[scores_df['dataset'] == ds_name]
        pred = dict(zip(ds_scores['node_id'].astype(str), ds_scores[score_col].astype(float)))
        
        sir_path = dataset_dir / f'{ds_name}.xlsx'
        if not sir_path.exists():
            continue
        
        try:
            sir_df = pd.read_excel(sir_path, sheet_name='SIR')
            node_col = 'Node' if 'Node' in sir_df.columns else sir_df.columns[0]
            sir_df[node_col] = sir_df[node_col].astype(str)
            beta_cols = [c for c in sir_df.columns if c.startswith('Beta')]
            
            for beta in beta_cols:
                sub = sir_df[[node_col, beta]].dropna()
                sir = dict(zip(sub[node_col].astype(str), sub[beta].astype(float)))
                result = compute_metrics(pred, sir, topk_frac=0.05)
                if result is None:
                    continue
                result.update({
                    'dataset': ds_name, 'method': method_id,
                    'family': 'learning', 'protocol': 'transfer',
                    'beta': beta, 'seed': 42,
                })
                all_rows.append(result)
        except Exception as e:
            print(f'  خطا در {ds_name}: {e}')
    
    return pd.DataFrame(all_rows)

print('تابع آماده')

# محاسبه برای ام‌آرسی‌ان‌ان
print('ام‌آرسی‌ان‌ان...')
mrcnn_metrics = compute_all_metrics_for_method(MRCNN_SCORES, 'mrcnn_score', 'mrcnn', DATASET_DIR)
print(f'  {len(mrcnn_metrics)} ردیف')

# محاسبه برای ای‌جی‌ان‌ان
print('ای‌جی‌ان‌ان...')
agnn_metrics = compute_all_metrics_for_method(AGNN_SCORES, 'agnn_score', 'agnn', DATASET_DIR)
print(f'  {len(agnn_metrics)} ردیف')

# محاسبه برای سی‌نینی
print('سی‌نینی...')
cnini_metrics = compute_all_metrics_for_method(CNINI_SCORES, 'cnini_score', 'cnini', DATASET_DIR)
print(f'  {len(cnini_metrics)} ردیف')

# محاسبه برای ای‌ام‌ال (امتیاز خام هر بتا جداگانه)
print('ای‌ام‌ال...')

eml_rows = []
if EML_SCORES_DIR.exists():
    for score_file in sorted(EML_SCORES_DIR.glob('*_eml_scores_lastbeta.csv')):
        ds_name = score_file.stem.replace('_eml_scores_lastbeta', '')
        eml_sc = pd.read_csv(score_file, dtype={'node_id': str})
        if 'eml_score' not in eml_sc.columns:
            score_col = [c for c in eml_sc.columns if 'score' in c.lower()]
            if score_col:
                eml_sc = eml_sc.rename(columns={score_col[0]: 'eml_score'})
            else:
                continue
        pred = dict(zip(eml_sc['node_id'].astype(str), eml_sc['eml_score'].astype(float)))
        
        sir_path = DATASET_DIR / f'{ds_name}.xlsx'
        if not sir_path.exists():
            continue
        sir_df = pd.read_excel(sir_path, sheet_name='SIR')
        node_col = 'Node' if 'Node' in sir_df.columns else sir_df.columns[0]
        sir_df[node_col] = sir_df[node_col].astype(str)
        beta_cols = [c for c in sir_df.columns if c.startswith('Beta')]
        
        for beta in beta_cols:
            sub = sir_df[[node_col, beta]].dropna()
            sir = dict(zip(sub[node_col].astype(str), sub[beta].astype(float)))
            result = compute_metrics(pred, sir, topk_frac=0.05)
            if result:
                result.update({'dataset': ds_name, 'method': 'eml',
                               'family': 'learning', 'protocol': 'in_dataset',
                               'beta': beta, 'seed': 42})
                eml_rows.append(result)

eml_metrics = pd.DataFrame(eml_rows)
print(f'  {len(eml_metrics)} ردیف')

# اگر فایل scores نبود، از eml_framework_metrics بخون
if eml_metrics.empty:
    eml_fw = PROJECT_ROOT / 'eml_framework_outputs' / 'eml_framework_metrics.csv'
    if eml_fw.exists():
        eml_raw = pd.read_csv(eml_fw)
        eml_metrics = pd.DataFrame({
            'dataset': eml_raw['dataset'], 'method': 'eml',
            'family': 'learning', 'protocol': 'in_dataset',
            'beta': eml_raw['beta_col'], 'seed': 42,
            'tau': eml_raw['kendall_tau'],
            'spearman': eml_raw.get('spearman_rho', np.nan),
            'jaccard_5pct': eml_raw.get('jaccard_at_5pct', np.nan),
            'monotonicity': np.nan,
            'n_common': eml_raw.get('n_nodes_graph', 0),
        })
        print(f'  (از فایل framework) {len(eml_metrics)} ردیف')

# محاسبه برای سی‌اس‌آرام (از فایل ژاکارد موجود)
print('سی‌اس‌آرام...')

csrm_beta_path = PROJECT_ROOT / 'csrm_per_beta_results.xlsx'
csrm_jaccard_path = PROJECT_ROOT / 'csrm_jaccard.xlsx'

csrm_rows = []
if csrm_beta_path.exists():
    csrm_raw = pd.read_excel(csrm_beta_path)
    # ژاکارد
    csrm_jac = pd.read_excel(csrm_jaccard_path) if csrm_jaccard_path.exists() else pd.DataFrame()
    
    for _, r in csrm_raw.iterrows():
        row = {
            'dataset': r['dataset'], 'method': 'csrm',
            'family': 'core', 'protocol': 'classical',
            'beta': r['beta_col'], 'seed': 42,
            'tau': float(r['CSRM_tau']),
            'spearman': np.nan,  # باید محاسبه بشه
            'jaccard_5pct': np.nan,
            'monotonicity': np.nan,
            'n_common': int(r.get('n_nodes', 0)),
        }
        # ژاکارد اگه موجوده
        if not csrm_jac.empty:
            jac_match = csrm_jac[(csrm_jac['dataset'] == r['dataset']) &
                                 (csrm_jac['beta_col'] == r['beta_col']) &
                                 (csrm_jac['method'] == 'CSRM') &
                                 (csrm_jac['top_frac'] == 0.05)]
            if not jac_match.empty:
                row['jaccard_5pct'] = float(jac_match.iloc[0]['jaccard'])
        csrm_rows.append(row)

csrm_metrics = pd.DataFrame(csrm_rows)
print(f'  {len(csrm_metrics)} ردیف')

# ادغام همه‌ی نتایج

common_cols = ['dataset', 'method', 'family', 'protocol', 'beta', 'seed',
               'tau', 'spearman', 'jaccard_5pct', 'monotonicity', 'n_common']

parts = []

# نتایج ساختاری
if not struct_metrics.empty:
    sm = struct_metrics.copy()
    col_map = {
        'jaccard_1': 'jaccard_1pct', 'jaccard_5': 'jaccard_5pct',
        'jaccard_10': 'jaccard_10pct',
    }
    sm = sm.rename(columns=col_map)
    for col in common_cols:
        if col not in sm.columns:
            sm[col] = np.nan
    parts.append(sm[common_cols])
    print(f'ساختاری: {len(sm)} ردیف')

# یادگیری
for name, df in [('mrcnn', mrcnn_metrics), ('agnn', agnn_metrics),
                  ('cnini', cnini_metrics), ('eml', eml_metrics),
                  ('csrm', csrm_metrics)]:
    if not df.empty:
        for col in common_cols:
            if col not in df.columns:
                df[col] = np.nan
        parts.append(df[common_cols])
        print(f'{name}: {len(df)} ردیف')

all_metrics = pd.concat(parts, ignore_index=True)
print(f'\nمجموع: {len(all_metrics)} ردیف')
print(f'روش‌ها ({all_metrics["method"].nunique()}): {sorted(all_metrics["method"].unique())}')
print(f'\nستون‌ها: {list(all_metrics.columns)}')
print(f'\nموجود بودن هر معیار:')
for col in ['tau', 'spearman', 'jaccard_5pct', 'monotonicity']:
    n_valid = all_metrics[col].notna().sum()
    print(f'  {col}: {n_valid}/{len(all_metrics)} ({n_valid/len(all_metrics)*100:.0f}%)')

# ذخیره نهایی

# فایل خام
all_metrics.to_csv(OUTPUT_DIR / 'all_18methods_full_metrics.csv', index=False)

# جداول محوری
with pd.ExcelWriter(OUTPUT_DIR / 'evaluation_tables.xlsx', engine='openpyxl') as w:
    # جدول ۱: ویژگی‌های ساختاری
    features_df.to_excel(w, sheet_name='Table1_Structure', index=False)
    
    # جدول ۳: رتبه‌بندی کلی
    for metric in ['tau', 'spearman', 'jaccard_5pct', 'monotonicity']:
        if all_metrics[metric].notna().sum() > 0:
            summary = all_metrics.groupby(['dataset', 'method'])[metric].mean().reset_index()
            pivot = summary.pivot(index='dataset', columns='method', values=metric).round(4)
            pivot.to_excel(w, sheet_name=f'Pivot_{metric}')
    
    # خلاصه کلی
    overall = []
    for method in sorted(all_metrics['method'].unique()):
        m = all_metrics[all_metrics['method'] == method]
        row = {'method': method, 'family': m['family'].iloc[0]}
        for metric in ['tau', 'spearman', 'jaccard_5pct', 'monotonicity']:
            ds_avg = m.groupby('dataset')[metric].mean()
            row[f'{metric}_mean'] = ds_avg.mean()
            row[f'{metric}_std'] = ds_avg.std()
        overall.append(row)
    overall_df = pd.DataFrame(overall).sort_values('tau_mean', ascending=False)
    overall_df.to_excel(w, sheet_name='Table3_Overall', index=False)

print('فایل‌ها ذخیره شدند:')
for f in sorted(OUTPUT_DIR.glob('*')):
    print(f'  {f.name}')

# نمایش جدول ۳ نهایی
print('جدول ۳ — رتبه‌بندی کلی روش‌ها:')
display(overall_df.round(4))