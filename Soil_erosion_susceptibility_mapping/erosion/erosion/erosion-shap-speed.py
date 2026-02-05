# -*- coding: utf-8 -*-
"""
Erosion susceptibility modeling (base + ensemble + raster prediction + SHAP)
OOF-stacking版（等价于 StackingClassifier(cv=K) 的“训练内OOF预测”思路）：
- 基模型：MLP / RF / XGB / KNN / SVC
- 集成：Voting（soft） + OOF Stacking（LogisticRegression 元学习器）
- 评估：AUC/F1/Acc/Sens/Spec/Kappa
- 输出：Excel结果、Top3 ROC、Top3 栅格预测
- SHAP：提升样本量；输出全部可视化PDF（beeswarm、bar、dependence TopK、waterfall、heatmap/violin fallback、decision plot）

关键修复：
- 将 VotingModel 从局部类改为全局类，避免 joblib.dump PicklingError
"""

import os
import warnings
from itertools import combinations

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =============================================================================
# 全局PDF字体：强制 Times New Roman + TrueType(避免Type3)，确保所有PDF输出一致
# =============================================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "pdf.fonttype": 42,   # embed TrueType fonts in PDF
    "ps.fonttype": 42,    # keep consistent for PS/EPS if ever used
    "mathtext.fontset": "stix"  # math text更接近Times风格（不改你正文逻辑）
})

from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
    recall_score, roc_auc_score, roc_curve, auc
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

from xgboost import XGBClassifier

import rasterio
from rasterio.windows import Window

import shap

warnings.filterwarnings("ignore")


# =============================================================================
# 配置路径和参数
# =============================================================================
OUTPUT_DIR = r'H:\rf\集成机器学习\机器学习\erosion'
INPUT_DIR = r'H:\rf\data'
INPUT_DATA_PATH = 'H:/rf/2015点位_cleaned.xlsx'
YEAR = '2015'

models_dir = os.path.join(OUTPUT_DIR, 'models')
results_dir = os.path.join(OUTPUT_DIR, 'results')
predictions_dir = os.path.join(OUTPUT_DIR, 'predictions')
figures_dir = os.path.join(OUTPUT_DIR, 'figures')
for d in [OUTPUT_DIR, models_dir, results_dir, predictions_dir, figures_dir]:
    os.makedirs(d, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.30

# 栅格预测分块
CHUNK_SIZE = 512
BATCH_SIZE = 50000
NODATA_FILL = 0.0
CLIP_ABS = 1e6

# OOF stacking
OOF_FOLDS = 5

# =============================================================================
# SHAP 策略（提升样本量 + 输出全部PDF图）
# =============================================================================
SHAP_BG = 200
SHAP_NSAMPLES = 600
SHAP_MAX_EVALS = 400

SHAP_TOPK_DEP = 10
SHAP_WATERFALL_N = 10
SHAP_DECISION_N = 200
SHAP_HEATMAP_MAX_DISPLAY = 30


print("=" * 70)
print(f"工作目录: {OUTPUT_DIR}")
print(f"年份: {YEAR}")
print("=" * 70)


# =============================================================================
# 工具函数
# =============================================================================
def infer_pos_label(y: pd.Series):
    uniq = sorted(pd.unique(y))
    if 1 in uniq:
        return 1
    return max(uniq)


def multiclass_specificity(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    spec = []
    for i in range(cm.shape[0]):
        tn = np.sum(np.delete(np.delete(cm, i, axis=0), i, axis=1))
        fp = np.sum(cm[:, i]) - cm[i, i]
        denom = (tn + fp)
        spec.append(tn / denom if denom != 0 else 0.0)
    return float(np.mean(spec))


def proba_of_label(estimator, X, pos_label):
    proba = estimator.predict_proba(X)
    classes = getattr(estimator, "classes_", None)
    if classes is None:
        if hasattr(estimator, "steps") and hasattr(estimator.steps[-1][1], "classes_"):
            classes = estimator.steps[-1][1].classes_
    if classes is None:
        return proba[:, 1]
    idx = int(np.where(np.array(classes) == pos_label)[0][0]) if pos_label in list(classes) else 1
    return proba[:, idx]


def clean_df_for_inference(df: pd.DataFrame):
    df = df.replace([np.inf, -np.inf], NODATA_FILL).fillna(NODATA_FILL)
    num_cols = df.select_dtypes(include=[np.number]).columns
    if len(num_cols) > 0:
        df[num_cols] = df[num_cols].clip(-CLIP_ABS, CLIP_ABS)
    return df


# =============================================================================
# 全局可pickle的 VotingModel（修复点：不能定义在函数内部）
# =============================================================================
class SoftVotingModel:
    """
    对多个基模型的正类概率做均值（soft voting）。
    返回predict_proba的两列：[P(0), P(1)]，适配 proba_of_label。
    """
    def __init__(self, estimators, pos_label_):
        self.estimators = estimators
        self.pos_label_ = pos_label_
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X):
        p = np.column_stack([proba_of_label(est, X, self.pos_label_) for est in self.estimators]).mean(axis=1)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        p = self.predict_proba(X)[:, 1]
        return (p >= 0.5).astype(int)


# =============================================================================
# OOF Stacking 自定义模型（用于“可直接栅格预测”的predict_proba）
# =============================================================================
class OOFStackingModel:
    """
    用 OOF 思路训练出的 stacking：
    - estimators: list of fitted base estimators（全量训练集fit后的）
    - meta_model: logistic regression（用OOF作为训练特征fit后）
    predict_proba(X):
        base->prob -> meta features -> meta_model.predict_proba
    """
    def __init__(self, estimators, meta_model, pos_label_):
        self.estimators = estimators
        self.meta_model = meta_model
        self.pos_label_ = pos_label_
        self.classes_ = np.array([0, 1])

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        meta = np.column_stack([proba_of_label(est, X, self.pos_label_) for est in self.estimators])
        return self.meta_model.predict_proba(meta)

    def predict(self, X):
        p = self.predict_proba(X)[:, 1]
        return (p >= 0.5).astype(int)


# =============================================================================
# 数据加载与预处理
# =============================================================================
print("\n正在加载数据...")
data = pd.read_excel(INPUT_DATA_PATH)

target_col = f"Agrade"
X = data.drop(target_col, axis=1)
y = data[target_col]

print(f"数据形状: {X.shape}, 标签分布: {y.value_counts().to_dict()}")
pos_label = infer_pos_label(y)
print(f"正类 pos_label = {pos_label}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)
print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")

# 特征定义
numeric_features = ['Elevation', 'GDP', 'L', 'Population', 'Precipitation', 'RVI',
                    'Slope', 'SOC', 'Temperature', 'NDVI', 'Aspect', 'Cultivation intensity']
categorical_features = ['LULC', 'Crop type', 'Soil texture']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse=True), categorical_features),
    ],
    remainder='drop'
)


# =============================================================================
# 基模型配置
# =============================================================================
def build_pipeline(clf):
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", clf)
    ])


BASE_MODELS = {
    "MLP": build_pipeline(
        MLPClassifier(
            random_state=RANDOM_STATE,
            max_iter=2000,
            hidden_layer_sizes=(100, 50),
            activation="relu",
            alpha=0.0005,
            early_stopping=True,
            n_iter_no_change=20,
            validation_fraction=0.1
        )
    ),
    "RF": build_pipeline(
        RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_estimators=500,
            max_depth=None,
            min_samples_split=5,
            n_jobs=-1
        )
    ),
    "XGB": build_pipeline(
        XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            n_jobs=-1
        )
    ),
    "KNN": build_pipeline(
        KNeighborsClassifier(
            n_neighbors=15,
            weights="distance"
        )
    ),
    "SVC": build_pipeline(
        SVC(
            probability=True,
            random_state=RANDOM_STATE,
            C=10,
            kernel="rbf",
            gamma="scale"
        )
    ),
}


# =============================================================================
# 训练与评估基模型
# =============================================================================
print("\n" + "=" * 70)
print("开始训练基模型（已彻底移除导致PicklingError的FunctionTransformer）")
print("=" * 70)

base_results = {}
base_best_models = {}

for name, pipe in BASE_MODELS.items():
    print(f"\n训练 {name} ...")
    pipe.fit(X_train, y_train)

    model_key = f"{YEAR}_BASE_{name}"
    model_path = os.path.join(models_dir, f"{model_key}.pkl")
    joblib.dump(pipe, model_path)
    print(f"  已保存: {model_path}")

    y_pred = pipe.predict(X_test)
    y_proba = proba_of_label(pipe, X_test, pos_label)

    metrics = {
        "f1": f1_score(y_test, y_pred, pos_label=pos_label),
        "auc": roc_auc_score((y_test == pos_label).astype(int), y_proba),
        "sensitivity": recall_score(y_test, y_pred, pos_label=pos_label),
        "specificity": multiclass_specificity(y_test, y_pred),
        "accuracy": accuracy_score(y_test, y_pred),
        "kappa": cohen_kappa_score(y_test, y_pred)
    }

    base_results[model_key] = metrics
    base_best_models[model_key] = pipe

    print(f"  AUC={metrics['auc']:.4f} | F1={metrics['f1']:.4f} | Acc={metrics['accuracy']:.4f}")


# =============================================================================
# 预计算基模型概率输出（用于快速集成）
# =============================================================================
print("\n" + "=" * 70)
print("预计算基模型概率输出（用于快速集成）")
print("=" * 70)

base_test_proba = {}
for name in BASE_MODELS.keys():
    key = f"{YEAR}_BASE_{name}"
    mdl = base_best_models[key]
    base_test_proba[key] = proba_of_label(mdl, X_test, pos_label)
print(f"已缓存 {len(base_test_proba)} 个基模型的概率输出。")


# =============================================================================
# 计算 OOF 概率（用于与原始 StackingClassifier(cv=5) 等价的堆叠）
# =============================================================================
print("\n" + "=" * 70)
print("计算 OOF 概率（用于与原始 StackingClassifier(cv=5) 等价的堆叠）")
print("=" * 70)

skf = StratifiedKFold(n_splits=OOF_FOLDS, shuffle=True, random_state=RANDOM_STATE)

oof_pred = {f"{YEAR}_BASE_{m}": np.zeros(len(X_train), dtype=float) for m in BASE_MODELS.keys()}

Xtr = X_train.reset_index(drop=True)
ytr = y_train.reset_index(drop=True)

for m in BASE_MODELS.keys():
    key = f"{YEAR}_BASE_{m}"
    print(f"  OOF: {key} ...")
    oof = np.zeros(len(Xtr), dtype=float)

    for _, (tr_idx, val_idx) in enumerate(skf.split(Xtr, ytr), 1):
        mdl = joblib.load(os.path.join(models_dir, f"{key}.pkl"))
        mdl.fit(Xtr.iloc[tr_idx], ytr.iloc[tr_idx])
        p = proba_of_label(mdl, Xtr.iloc[val_idx], pos_label)
        oof[val_idx] = p

    oof_pred[key] = oof

print("OOF 概率计算完成。")


# =============================================================================
# 训练集成模型（Voting + OOF Stacking）
# =============================================================================
print("\n" + "=" * 70)
print("开始训练集成模型（OOF Stacking + 缓存概率）")
print("=" * 70)

ensemble_results = {}
y_test_bin = (y_test == pos_label).astype(int).values

def eval_from_proba(y_true_bin, y_true_label, y_pred_label, y_proba_pos):
    return {
        "f1": f1_score(y_true_label, y_pred_label, pos_label=pos_label),
        "auc": roc_auc_score(y_true_bin, y_proba_pos),
        "sensitivity": recall_score(y_true_label, y_pred_label, pos_label=pos_label),
        "specificity": multiclass_specificity(y_true_label, y_pred_label),
        "accuracy": accuracy_score(y_true_label, y_pred_label),
        "kappa": cohen_kappa_score(y_true_label, y_pred_label),
    }

base_names = list(BASE_MODELS.keys())

for n in [2, 3, 4, 5]:
    print(f"\n组合规模 n={n} ...")
    for combo in combinations(base_names, n):
        combo_name = "+".join(combo)

        # Voting（soft）
        proba_stack = np.column_stack([base_test_proba[f"{YEAR}_BASE_{m}"] for m in combo])
        vote_proba = proba_stack.mean(axis=1)
        vote_pred = (vote_proba >= 0.5).astype(int)

        vote_key = f"{YEAR}_VOTING_{combo_name}"
        ensemble_results[vote_key] = eval_from_proba(y_test_bin, y_test.values, vote_pred, vote_proba)

        # OOF Stacking（LogReg）
        X_meta_train = np.column_stack([oof_pred[f"{YEAR}_BASE_{m}"] for m in combo])
        y_meta_train = (ytr == pos_label).astype(int).values

        meta = LogisticRegression(solver="lbfgs", max_iter=2000)
        meta.fit(X_meta_train, y_meta_train)

        test_meta = np.column_stack([base_test_proba[f"{YEAR}_BASE_{m}"] for m in combo])
        stack_proba = meta.predict_proba(test_meta)[:, 1]
        stack_pred = (stack_proba >= 0.5).astype(int)

        stack_key = f"{YEAR}_STACKING_{combo_name}"
        ensemble_results[stack_key] = eval_from_proba(y_test_bin, y_test.values, stack_pred, stack_proba)

print("\n" + "=" * 70)
print("集成模型结果（Top 10 by AUC）")
print("=" * 70)

sorted_ens = sorted(ensemble_results.items(), key=lambda x: x[1]["auc"], reverse=True)[:10]
for k, res in sorted_ens:
    print(f"\n{k}:")
    print(f"  F1={res['f1']:.4f} | AUC={res['auc']:.4f} | Sens={res['sensitivity']:.4f} | "
          f"Spec={res['specificity']:.4f} | Acc={res['accuracy']:.4f} | Kappa={res['kappa']:.4f}")

print("\n保存结果到 Excel ...")
pd.DataFrame(base_results).to_excel(os.path.join(results_dir, f"{YEAR}_base_results.xlsx"))
pd.DataFrame(ensemble_results).to_excel(os.path.join(results_dir, f"{YEAR}_ensemble_results.xlsx"))
print(f"结果已保存到: {results_dir}")


# =============================================================================
# 选Top3模型
# =============================================================================
all_results = {**base_results, **ensemble_results}
sorted_models = sorted(all_results.items(), key=lambda x: x[1]["auc"], reverse=True)[:3]

print("\n" + "=" * 70)
print("Top 3 模型（按 AUC）")
print("=" * 70)
for i, (k, res) in enumerate(sorted_models, 1):
    print(f"{i}. {k} | AUC={res['auc']:.4f} | F1={res['f1']:.4f} | Acc={res['accuracy']:.4f}")


# =============================================================================
# 构建并保存Top3模型对象（保证后续栅格预测/ROC/SHAP可用）
# =============================================================================
def build_and_save_ensemble_model(model_key: str):
    if model_key in base_best_models:
        return base_best_models[model_key]

    if model_key.startswith(f"{YEAR}_VOTING_"):
        combo_name = model_key.replace(f"{YEAR}_VOTING_", "")
        combo = combo_name.split("+")
        estimators = [base_best_models[f"{YEAR}_BASE_{m}"] for m in combo]
        mdl = SoftVotingModel(estimators, pos_label)
        out = os.path.join(models_dir, f"{model_key}.pkl")
        joblib.dump(mdl, out)
        return mdl

    if model_key.startswith(f"{YEAR}_STACKING_"):
        combo_name = model_key.replace(f"{YEAR}_STACKING_", "")
        combo = combo_name.split("+")

        X_meta_train = np.column_stack([oof_pred[f"{YEAR}_BASE_{m}"] for m in combo])
        y_meta_train = (ytr == pos_label).astype(int).values
        meta = LogisticRegression(solver="lbfgs", max_iter=2000)
        meta.fit(X_meta_train, y_meta_train)

        estimators = [base_best_models[f"{YEAR}_BASE_{m}"] for m in combo]
        mdl = OOFStackingModel(estimators=estimators, meta_model=meta, pos_label_=pos_label)
        out = os.path.join(models_dir, f"{model_key}.pkl")
        joblib.dump(mdl, out)
        return mdl

    raise ValueError(f"Unknown model_key: {model_key}")


top_models = {}
for k, _ in sorted_models:
    mdl_path = os.path.join(models_dir, f"{k}.pkl")
    if os.path.exists(mdl_path):
        top_models[k] = joblib.load(mdl_path)
    else:
        top_models[k] = build_and_save_ensemble_model(k)


# =============================================================================
# ROC曲线（Top3）
# =============================================================================
print("\n" + "=" * 70)
print("生成 ROC 曲线图（Top 3）")
print("=" * 70)

plt.figure(figsize=(10, 8))
for model_key, _ in sorted_models:
    mdl = top_models[model_key]
    y_proba = proba_of_label(mdl, X_test, pos_label)
    fpr, tpr, _ = roc_curve(y_test_bin, y_proba)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f"{model_key} (AUC = {roc_auc:.2f})")

plt.plot([0, 1], [0, 1], linestyle='--', color='gray', linewidth=2, label='Random')
plt.xlabel('False Positive Rate', fontsize=22, fontfamily='Times New Roman')
plt.ylabel('True Positive Rate', fontsize=22, fontfamily='Times New Roman')
plt.title(f'ROC Curves of Top 3 Models ({YEAR})', fontsize=22, fontfamily='Times New Roman')
legend_properties = {'family': 'Times New Roman', 'size': 12}
plt.legend(loc='lower right', prop=legend_properties, frameon=False)
plt.xticks(fontsize=16, fontfamily='Times New Roman')
plt.yticks(fontsize=16, fontfamily='Times New Roman')
plt.grid(True, linestyle=':', alpha=1)

roc_pdf_path = os.path.join(figures_dir, f'{YEAR}_Soil_erosion_roc_curves.pdf')
plt.savefig(roc_pdf_path, format='pdf', dpi=600, bbox_inches='tight')
plt.close()
print(f"ROC 曲线图已保存: {roc_pdf_path}")


# =============================================================================
# 栅格预测（Top3）— 快速版 + 清洗inf/极值
# =============================================================================
def predict_raster_fast(model, feature_names, input_dir, output_path, chunk_size=CHUNK_SIZE):
    print(f"  开始栅格预测 -> {output_path}")

    sample_path = os.path.join(input_dir, f"{feature_names[0]}.tif")
    with rasterio.open(sample_path) as src:
        meta = src.meta.copy()
        height, width = src.height, src.width

    meta.update({
        'driver': 'GTiff',
        'count': 1,
        'dtype': rasterio.float32,
        'nodata': None
    })

    with rasterio.open(output_path, 'w', **meta) as dst:
        for i in range(0, height, chunk_size):
            for j in range(0, width, chunk_size):
                window = Window(
                    col_off=j, row_off=i,
                    width=min(chunk_size, width - j),
                    height=min(chunk_size, height - i)
                )

                stack = np.empty((window.height, window.width, len(feature_names)), dtype=np.float32)

                for k, feat in enumerate(feature_names):
                    tif_path = os.path.join(input_dir, f"{feat}.tif")
                    with rasterio.open(tif_path) as src:
                        arr = src.read(1, window=window).astype(np.float32)
                        arr = np.nan_to_num(arr, nan=NODATA_FILL, posinf=NODATA_FILL, neginf=NODATA_FILL)
                        stack[:, :, k] = arr

                n_pix = stack.shape[0] * stack.shape[1]
                df = pd.DataFrame(stack.reshape(n_pix, len(feature_names)), columns=feature_names)
                df = clean_df_for_inference(df)

                proba = np.zeros(len(df), dtype=np.float32)
                for start in range(0, len(df), BATCH_SIZE):
                    end = min(start + BATCH_SIZE, len(df))
                    batch = clean_df_for_inference(df.iloc[start:end])
                    proba[start:end] = proba_of_label(model, batch, pos_label).astype(np.float32)

                out_arr = proba.reshape(window.height, window.width)
                dst.write(out_arr, 1, window=window)


print("\n" + "=" * 70)
print("开始栅格预测（Top 3）")
print("=" * 70)

for rank, (model_key, res) in enumerate(sorted_models, 1):
    mdl = top_models[model_key]
    safe_name = model_key.replace("+", "_")
    out_path = os.path.join(predictions_dir, f"{YEAR}_prediction_{safe_name}.tif")
    print(f"\n第 {rank} 名：{model_key} | AUC={res['auc']:.4f}")
    predict_raster_fast(mdl, X.columns.tolist(), INPUT_DIR, out_path)
    print(f"  预测完成：{out_path}")


# =============================================================================
# SHAP（最优模型）— 提升样本量 + 输出全部可视化PDF
# =============================================================================
best_model_name = sorted_models[0][0]
print("\n" + "=" * 70)
print(f"开始 SHAP 解释（最优模型）：{best_model_name}")
print("=" * 70)

best_model = top_models[best_model_name]

bg_n = min(SHAP_BG, len(X_train))
explain_n = min(SHAP_NSAMPLES, len(X_test))

background = X_train.sample(bg_n, random_state=RANDOM_STATE)
test_sample = X_test.sample(explain_n, random_state=RANDOM_STATE)

print(f"背景样本数: {bg_n}")
print(f"解释样本数: {explain_n}")

feature_names = X.columns.tolist()
safe_best = best_model_name.replace("+", "_")

def f_predict_proba_pos(X_):
    if not isinstance(X_, pd.DataFrame):
        X_ = pd.DataFrame(X_, columns=feature_names)
    X_ = clean_df_for_inference(X_)
    return proba_of_label(best_model, X_, pos_label)

explainer = shap.Explainer(f_predict_proba_pos, background, algorithm="permutation")
shap_values = explainer(test_sample, max_evals=SHAP_MAX_EVALS)

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 12

# 1) Summary (beeswarm)
summary_pdf_path = os.path.join(figures_dir, f"{YEAR}_{safe_best}_shap_summary_beeswarm.pdf")
shap.plots.beeswarm(shap_values, show=False, max_display=SHAP_HEATMAP_MAX_DISPLAY)
plt.savefig(summary_pdf_path, format="pdf", dpi=600, bbox_inches="tight")
plt.close()

# 2) Summary (bar)
bar_pdf_path = os.path.join(figures_dir, f"{YEAR}_{safe_best}_shap_summary_bar.pdf")
shap.plots.bar(shap_values, show=False, max_display=SHAP_HEATMAP_MAX_DISPLAY)
plt.savefig(bar_pdf_path, format="pdf", dpi=600, bbox_inches="tight")
plt.close()

# 3) Dependence plots TopK
mean_abs = np.abs(shap_values.values).mean(axis=0)
imp_order = np.argsort(mean_abs)[::-1]
topk = min(SHAP_TOPK_DEP, len(feature_names))
top_features = [feature_names[i] for i in imp_order[:topk]]

dep_dir = os.path.join(figures_dir, f"{YEAR}_{safe_best}_dependence")
os.makedirs(dep_dir, exist_ok=True)

for feat in top_features:
    dep_pdf = os.path.join(dep_dir, f"{YEAR}_{safe_best}_shap_dependence_{feat}.pdf")
    plt.figure(figsize=(10, 8))
    shap.dependence_plot(feat, shap_values.values, test_sample, show=False)
    plt.savefig(dep_pdf, format="pdf", dpi=600, bbox_inches="tight")
    plt.close()

# 4) Waterfall 前N样本
wf_dir = os.path.join(figures_dir, f"{YEAR}_{safe_best}_waterfall")
os.makedirs(wf_dir, exist_ok=True)

wf_n = min(SHAP_WATERFALL_N, explain_n)
for i in range(wf_n):
    wf_pdf = os.path.join(wf_dir, f"{YEAR}_{safe_best}_shap_waterfall_{i}.pdf")
    plt.figure(figsize=(12, 10))
    shap.plots.waterfall(shap_values[i], show=False, max_display=SHAP_HEATMAP_MAX_DISPLAY)
    plt.savefig(wf_pdf, format="pdf", dpi=600, bbox_inches="tight")
    plt.close()

# 5) Heatmap（如不支持回退为violin）
heat_pdf_path = os.path.join(figures_dir, f"{YEAR}_{safe_best}_shap_heatmap.pdf")
fallback_violin_pdf = os.path.join(figures_dir, f"{YEAR}_{safe_best}_shap_violin_fallback.pdf")

try:
    plt.figure(figsize=(14, 10))
    shap.plots.heatmap(shap_values, show=False, max_display=SHAP_HEATMAP_MAX_DISPLAY)
    plt.savefig(heat_pdf_path, format="pdf", dpi=600, bbox_inches="tight")
    plt.close()
    heatmap_saved = True
except Exception:
    heatmap_saved = False
    plt.figure(figsize=(14, 10))
    shap.summary_plot(
        shap_values.values,
        test_sample,
        plot_type="violin",
        show=False,
        max_display=SHAP_HEATMAP_MAX_DISPLAY
    )
    plt.savefig(fallback_violin_pdf, format="pdf", dpi=600, bbox_inches="tight")
    plt.close()

# 6) Decision plot（可选）
decision_n = min(SHAP_DECISION_N, explain_n)
decision_pdf = os.path.join(figures_dir, f"{YEAR}_{safe_best}_shap_decision.pdf")
try:
    sv_sub = shap_values[:decision_n]
    plt.figure(figsize=(14, 10))
    shap.decision_plot(
        sv_sub.base_values,
        sv_sub.values,
        sv_sub.data,
        feature_names=feature_names,
        show=False
    )
    plt.savefig(decision_pdf, format="pdf", dpi=600, bbox_inches="tight")
    plt.close()
    decision_saved = True
except Exception:
    decision_saved = False

# 7) 保存SHAP值与重要性
shap_values_path = os.path.join(results_dir, f"{YEAR}_{safe_best}_shap_values.xlsx")
pd.DataFrame(shap_values.values, columns=feature_names).to_excel(shap_values_path, index=False)

imp_df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs}).sort_values("mean_abs_shap", ascending=False)
shap_imp_path = os.path.join(results_dir, f"{YEAR}_{safe_best}_shap_feature_importance.xlsx")
imp_df.to_excel(shap_imp_path, index=False)

print("SHAP 输出完成：")
print(f"  Summary(beeswarm): {summary_pdf_path}")
print(f"  Summary(bar):      {bar_pdf_path}")
print(f"  Dependence(top{topk}): 目录 {dep_dir}")
print(f"  Waterfall(N={wf_n}):   目录 {wf_dir}")
if heatmap_saved:
    print(f"  Heatmap:           {heat_pdf_path}")
else:
    print(f"  Heatmap不支持，已回退为Violin: {fallback_violin_pdf}")
if decision_saved:
    print(f"  Decision plot:     {decision_pdf}")
else:
    print("  Decision plot 未生成（版本/接口差异导致），不影响主流程。")
print(f"  Values:            {shap_values_path}")
print(f"  Importance:        {shap_imp_path}")


print("\n" + "=" * 70)
print("所有处理完成！")
print("=" * 70)
print(f"主目录: {OUTPUT_DIR}")
print(f"models: {models_dir} | results: {results_dir} | predictions: {predictions_dir} | figures: {figures_dir}")
print(f"\n最优模型: {best_model_name}")
print(f"  AUC: {all_results[best_model_name]['auc']:.4f}")
print(f"  F1:  {all_results[best_model_name]['f1']:.4f}")
print(f"  Acc: {all_results[best_model_name]['accuracy']:.4f}")
print("=" * 70)
