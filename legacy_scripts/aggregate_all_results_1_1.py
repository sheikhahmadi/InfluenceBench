# Jupyter-only: !pip install openpyxl

from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats
import json, time, warnings
warnings.filterwarnings('ignore')

# مسیرها — تنظیم کنید
PROJECT_ROOT = Path('/home/ec2-user/SageMaker/BenchmarkPaper')
DATASET_DIR = PROJECT_ROOT / 'datasets'
OUTPUT_DIR = PROJECT_ROOT / 'final_aggregation'
OUTPUT_DIR.mkdir(exist_ok=True)

STRUCT_DIR = PROJECT_ROOT / 'results/unified_benchmark_final'
MRCNN_DIR = PROJECT_ROOT / 'results/mrcnn_framework_outputs'
AGNN_DIR = PROJECT_ROOT / 'results/agnn_framework_outputs'
CNINI_DIR = PROJECT_ROOT / 'results/cnini_framework_outputs'
EML_DIR = PROJECT_ROOT / 'results/eml_outputs'
EML_FW_DIR = PROJECT_ROOT / 'results/eml_framework_outputs'

print('بررسی مسیرها:')
for name, path in [('datasets', DATASET_DIR), ('structural', STRUCT_DIR),
                    ('mrcnn', MRCNN_DIR), ('agnn', AGNN_DIR),
                    ('cnini', CNINI_DIR), ('eml', EML_DIR)]:
    print(f'  {name:12s}: {"✓" if path.exists() else "✗"} {path}')

# بخش ۱: خواندن نتایج ساختاری (تاو آماده)

struct_raw = pd.read_csv(STRUCT_DIR / 'all_methods_raw_metrics.csv')
print(f'نتایج ساختاری: {len(struct_raw)} ردیف')
print(f'  روش‌ها ({struct_raw["method"].nunique()}): {sorted(struct_raw["method"].unique())}')
print(f'  دیتاست‌ها ({struct_raw["dataset"].nunique()}): {sorted(struct_raw["dataset"].unique())}')

# نرمال‌سازی ستون‌ها
struct_df = struct_raw.rename(columns={'kendall_tau': 'tau', 'beta_col': 'beta'} if 'kendall_tau' in struct_raw.columns else {})
if 'tau' not in struct_df.columns and 'kendall_tau' not in struct_df.columns:
    print('هشدار: ستون tau پیدا نشد!')
    print(f'  ستون‌ها: {list(struct_df.columns)}')

# بخش ۲: تابع محاسبه تاو برای یک روش یادگیری

def compute_tau_for_learning_method(scores_csv_path, score_col, method_id, dataset_dir):
    """
    خواندن امتیازهای خام یک روش یادگیری و محاسبه کندال تاو
    با مقایسه با اس‌آی‌آر هر دیتاست
    """
    scores_df = pd.read_csv(scores_csv_path, dtype={'node_id': str})
    all_rows = []
    
    for ds_name in sorted(scores_df['dataset'].unique()):
        ds_scores = scores_df[scores_df['dataset'] == ds_name]
        pred = dict(zip(ds_scores['node_id'].astype(str), ds_scores[score_col].astype(float)))
        
        # پیدا کردن فایل دیتاست
        sir_path = dataset_dir / f'{ds_name}.xlsx'
        if not sir_path.exists():
            print(f'  [رد] {ds_name}: فایل اس‌آی‌آر پیدا نشد')
            continue
        
        try:
            sir_df = pd.read_excel(sir_path, sheet_name='SIR')
            node_col = 'Node' if 'Node' in sir_df.columns else sir_df.columns[0]
            sir_df[node_col] = sir_df[node_col].astype(str)
            beta_cols = [c for c in sir_df.columns if c.startswith('Beta')]
            
            for beta in beta_cols:
                sub = sir_df[[node_col, beta]].dropna()
                sir = dict(zip(sub[node_col].astype(str), sub[beta].astype(float)))
                common = sorted(set(pred) & set(sir))
                if len(common) < 3:
                    continue
                p = [pred[n] for n in common]
                s = [sir[n] for n in common]
                if len(set(np.round(p, 12))) <= 1 or len(set(np.round(s, 12))) <= 1:
                    tau_val = np.nan
                else:
                    tau_val, _ = stats.kendalltau(p, s)
                all_rows.append({
                    'dataset': ds_name, 'method': method_id,
                    'family': 'learning', 'protocol': 'transfer',
                    'beta': beta, 'seed': 42,
                    'tau': float(tau_val) if tau_val == tau_val else np.nan,
                    'n_common': len(common),
                })
        except Exception as e:
            print(f'  [خطا] {ds_name}: {e}')
    
    return pd.DataFrame(all_rows)

print('تابع محاسبه تاو آماده')

# بخش ۳: محاسبه تاو برای ام‌آرسی‌ان‌ان

print('محاسبه تاو برای ام‌آرسی‌ان‌ان...')
mrcnn_df = compute_tau_for_learning_method(
    MRCNN_DIR / 'mrcnn_node_scores.csv', 'mrcnn_score', 'mrcnn', DATASET_DIR)
print(f'  {len(mrcnn_df)} ردیف از {mrcnn_df["dataset"].nunique()} دیتاست')
print(f'  میانگین تاو: {mrcnn_df["tau"].mean():.4f}')

# بخش ۴: محاسبه تاو برای ای‌جی‌ان‌ان

print('محاسبه تاو برای ای‌جی‌ان‌ان...')
agnn_df = compute_tau_for_learning_method(
    AGNN_DIR / 'agnn_node_scores.csv', 'agnn_score', 'agnn', DATASET_DIR)
print(f'  {len(agnn_df)} ردیف از {agnn_df["dataset"].nunique()} دیتاست')
print(f'  میانگین تاو: {agnn_df["tau"].mean():.4f}')

# بخش ۵: محاسبه تاو برای سی‌نینی

print('محاسبه تاو برای سی‌نینی...')
cnini_df = compute_tau_for_learning_method(
    CNINI_DIR / 'cnini_node_scores.csv', 'cnini_score', 'cnini', DATASET_DIR)
print(f'  {len(cnini_df)} ردیف از {cnini_df["dataset"].nunique()} دیتاست')
print(f'  میانگین تاو: {cnini_df["tau"].mean():.4f}')

# بخش ۶: خواندن تاو ای‌ام‌ال

print('خواندن نتایج ای‌ام‌ال...')

# نسخه جدید framework-aligned
eml_fw_path = PROJECT_ROOT / 'results' / 'eml_outputs' / 'eml_framework_metrics.csv'
eml_old_path = EML_DIR / 'eml_all_results.xlsx'

if eml_fw_path.exists():
    eml_raw = pd.read_csv(eml_fw_path)
    eml_df = pd.DataFrame({
        'dataset': eml_raw['dataset'], 'method': 'eml',
        'family': 'learning', 'protocol': 'in_dataset',
        'beta': eml_raw['beta_col'], 'seed': 42,
        'tau': eml_raw['kendall_tau'].astype(float),
        'n_common': eml_raw.get('n_nodes_graph', 0),
    })
    print(f'  (نسخه framework) {len(eml_df)} ردیف از {eml_df["dataset"].nunique()} دیتاست')
elif eml_old_path.exists():
    eml_raw = pd.read_excel(eml_old_path)
    eml_df = pd.DataFrame({
        'dataset': eml_raw['dataset'], 'method': 'eml',
        'family': 'learning', 'protocol': 'in_dataset',
        'beta': eml_raw['beta_col'], 'seed': 42,
        'tau': eml_raw['EML_tau'].astype(float),
        'n_common': eml_raw.get('n_common', 0),
    })
    print(f'  (نسخه قدیمی) {len(eml_df)} ردیف از {eml_df["dataset"].nunique()} دیتاست')
else:
    eml_df = pd.DataFrame()
    print('  فایل ای‌ام‌ال پیدا نشد')

if not eml_df.empty:
    print(f'  میانگین تاو: {eml_df["tau"].mean():.4f}')

# بخش ۷: ادغام همه‌ی نتایج

common_cols = ['dataset', 'method', 'family', 'protocol', 'beta', 'seed', 'tau', 'n_common']

parts = []

# ساختاری
s = struct_df.copy()
for col in common_cols:
    if col not in s.columns:
        s[col] = np.nan
parts.append(s[common_cols])

# یادگیری
for df in [mrcnn_df, agnn_df, cnini_df, eml_df]:
    if not df.empty:
        for col in common_cols:
            if col not in df.columns:
                df[col] = np.nan
        parts.append(df[common_cols])

all_metrics = pd.concat(parts, ignore_index=True)

print(f'مجموع کل: {len(all_metrics)} ردیف')
print(f'روش‌ها ({all_metrics["method"].nunique()}): {sorted(all_metrics["method"].unique())}')
print(f'دیتاست‌ها ({all_metrics["dataset"].nunique()}): {sorted(all_metrics["dataset"].unique())}')
print(f'تاوهای خالی: {all_metrics["tau"].isna().sum()}')
print(f'تاوهای منفی: {(all_metrics["tau"] < 0).sum()}')

# بخش ۸: جدول محوری اصلی بنچمارک

summary = all_metrics.groupby(['dataset', 'method'])['tau'].agg(['mean', 'std']).reset_index()
summary.columns = ['dataset', 'method', 'tau_mean', 'tau_std']

pivot = summary.pivot(index='dataset', columns='method', values='tau_mean').round(4)

print('جدول اصلی بنچمارک — میانگین کندال تاو:')
print()
display(pivot)

# بهترین روش هر دیتاست
print()
print('بهترین روش هر دیتاست:')
for ds in pivot.index:
    best = pivot.loc[ds].idxmax()
    val = pivot.loc[ds].max()
    print(f'  {ds:35s} -> {best:12s} ({val:.4f})')

# رتبه‌بندی کلی
print()
print('رتبه‌بندی کلی (میانگین روی همه دیتاست‌ها):')
method_avg = pivot.mean().sort_values(ascending=False)
for rank, (method, val) in enumerate(method_avg.items(), 1):
    print(f'  {rank:2d}. {method:12s}: {val:.4f}')

# بخش ۹: ذخیره نهایی

# فایل‌های خروجی
all_metrics.to_csv(OUTPUT_DIR / 'all_17methods_raw.csv', index=False)
summary.to_csv(OUTPUT_DIR / 'all_17methods_summary.csv', index=False)
pivot.to_csv(OUTPUT_DIR / 'benchmark_pivot_17methods.csv')

with pd.ExcelWriter(OUTPUT_DIR / 'benchmark_complete_17methods.xlsx', engine='openpyxl') as w:
    all_metrics.to_excel(w, sheet_name='Raw', index=False)
    summary.to_excel(w, sheet_name='Summary', index=False)
    pivot.to_excel(w, sheet_name='Pivot')
    # جدول انحراف معیار
    pivot_std = summary.pivot(index='dataset', columns='method', values='tau_std').round(4)
    pivot_std.to_excel(w, sheet_name='Pivot_Std')

print('فایل‌های ذخیره‌شده:')
for f in sorted(OUTPUT_DIR.glob('*')):
    print(f'  {f.name} ({f.stat().st_size / 1024:.0f} کیلوبایت)')

print(f'\nتمام: {all_metrics["method"].nunique()} روش × {all_metrics["dataset"].nunique()} دیتاست')



