# -*- coding: utf-8 -*-
"""
Split Script B: Susceptibility mapping (raster prediction) ONLY

Prerequisite:
- Run Script A first to generate:
  results/{YEAR}_top_models.json
  models/{model_key}.pkl

Outputs:
- predictions/{YEAR}_prediction_{model_key}.tif
"""

import os
import json
import joblib
import numpy as np
import pandas as pd

import rasterio
from rasterio.windows import Window

# =============================================================================
# 你只需要改这几个路径
# =============================================================================
OUTPUT_DIR = r'H:\rf\集成机器学习\机器学习\erosion'
INPUT_DIR = r'H:\rf\data'   # 存放各因子栅格：{feat}.tif 的目录
YEAR = "2015"

results_dir = os.path.join(OUTPUT_DIR, "results")
models_dir = os.path.join(OUTPUT_DIR, "models")
predictions_dir = os.path.join(OUTPUT_DIR, "predictions")
os.makedirs(predictions_dir, exist_ok=True)

TOP_JSON = os.path.join(results_dir, f"{YEAR}_top_models.json")

# =============================================================================
# 栅格预测分块参数（保持你原来的逻辑）
# =============================================================================
CHUNK_SIZE = 512
BATCH_SIZE = 50000
NODATA_FILL = 0.0
CLIP_ABS = 1e6


# =============================================================================
# 工具函数
# =============================================================================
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


def predict_raster_fast(model, feature_names, input_dir, output_path, pos_label, chunk_size=CHUNK_SIZE):
    print(f"  开始栅格预测 -> {output_path}")

    sample_path = os.path.join(input_dir, f"{feature_names[0]}.tif")
    if not os.path.exists(sample_path):
        raise FileNotFoundError(f"未找到样例栅格: {sample_path}\n请确认 INPUT_DIR 与栅格命名是否为 {feature_names[0]}.tif")

    with rasterio.open(sample_path) as src:
        meta = src.meta.copy()
        height, width = src.height, src.width

    meta.update({
        "driver": "GTiff",
        "count": 1,
        "dtype": rasterio.float32,
        "nodata": None
    })

    with rasterio.open(output_path, "w", **meta) as dst:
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
                    if not os.path.exists(tif_path):
                        raise FileNotFoundError(f"缺少栅格因子文件: {tif_path}")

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


# =============================================================================
# 主流程
# =============================================================================
print("=" * 70)
print("脚本B：敏感性/易感性制图（仅栅格预测）")
print("=" * 70)

if not os.path.exists(TOP_JSON):
    raise FileNotFoundError(f"未找到Top3元信息JSON: {TOP_JSON}\n请先运行脚本A生成该文件。")

with open(TOP_JSON, "r", encoding="utf-8") as f:
    meta = json.load(f)

pos_label = meta["pos_label"]
feature_names = meta["feature_names"]
top3 = meta["top3"]

print(f"YEAR = {YEAR}")
print(f"pos_label = {pos_label}")
print(f"特征数 = {len(feature_names)}")
print("Top3模型：")
for i, item in enumerate(top3, 1):
    print(f"  {i}. {item['model_key']} | AUC={item['auc']:.4f}")

print("\n" + "=" * 70)
print("开始栅格预测（Top3）")
print("=" * 70)

for rank, item in enumerate(top3, 1):
    model_key = item["model_key"]
    auc_ = item["auc"]

    mdl_path = os.path.join(models_dir, f"{model_key}.pkl")
    if not os.path.exists(mdl_path):
        raise FileNotFoundError(
            f"未找到模型文件: {mdl_path}\n"
            f"请确认脚本A已输出该pkl，或models_dir配置正确。"
        )

    model = joblib.load(mdl_path)
    safe_name = model_key.replace("+", "_")
    out_path = os.path.join(predictions_dir, f"{YEAR}_prediction_{safe_name}.tif")

    print(f"\n第 {rank} 名：{model_key} | AUC={auc_:.4f}")
    predict_raster_fast(model, feature_names, INPUT_DIR, out_path, pos_label)
    print(f"  预测完成：{out_path}")

print("\n" + "=" * 70)
print("脚本B完成！")
print("=" * 70)
print(f"输出目录: {predictions_dir}")
