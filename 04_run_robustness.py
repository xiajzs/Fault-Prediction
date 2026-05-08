#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
scripts/04_run_robustness.py
==============================
鲁棒性实验（更新版）。

三类扰动（基于真实分布，非均匀噪声）：
1. Gaussian noise: N(0, σ²) 对数值特征
2. Missing dropout: 随机置零
3. Outlier: 基于训练集 99th percentile 生成的离群值

运行：
    python scripts/04_run_robustness.py
"""

import sys
import time
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import set_global_seed, get_run_id, setup_logging, get_results_path, format_duration
from src.data import load_raw_data, create_experiment_sample, stratified_train_test_split
from src.preprocessing import PreprocessingPipeline
from src.models import create_model, get_preprocessing_type, is_tabpfn_model
from src.evaluation import compute_all_metrics

logger = None

SAMPLE_SIZE = 500
N_SEEDS = 5
TEST_SIZE = 0.2
MODELS = ["TabPFN", "CatBoost", "LightGBM"]

# 扰动参数
NOISE_LEVELS = [0.0, 0.05, 0.10, 0.20]
MISSING_LEVELS = [0.0, 0.05, 0.10, 0.20]
OUTLIER_LEVELS = [0.0, 0.05, 0.10, 0.20]

def apply_gaussian_noise(X: np.ndarray, sigma: float, numeric_indices: list) -> np.ndarray:
    """对数值特征添加高斯噪声。"""
    X_noisy = X.copy()
    for idx in numeric_indices:
        if idx < X.shape[1]:
            noise = np.random.normal(0, sigma, size=X.shape[0])
            X_noisy[:, idx] = X_noisy[:, idx] + noise
    return X_noisy


def apply_missing_dropout(X: np.ndarray, dropout_rate: float, numeric_indices: list) -> np.ndarray:
    """随机将数值特征置零。"""
    X_masked = X.copy()
    for idx in numeric_indices:
        if idx < X.shape[1]:
            mask = np.random.random(size=X.shape[0]) < dropout_rate
            X_masked[mask, idx] = 0.0
    return X_masked


def apply_outliers(X: np.ndarray, outlier_rate: float, train_stats: dict, numeric_indices: list) -> np.ndarray:
    """
    基于训练集统计生成离群值。

    使用训练集的 99th percentile 作为上限，超出部分替换为 outlier_value。
    outlier_value 基于训练集分布的 1.5×IQR 扩展。
    """
    X_out = X.copy()
    for idx in numeric_indices:
        # idx is an integer (0-indexed position in the processed numeric array)
        if idx >= X.shape[1] or idx not in train_stats:
            continue

        p99 = train_stats[idx]['p99']
        p1 = train_stats[idx]['p1']
        iqr = p99 - p1
        outlier_val = p99 + 1.5 * iqr if iqr > 0 else p99 * 1.5

        mask = np.random.random(size=X.shape[0]) < outlier_rate
        X_out[mask, idx] = outlier_val

    return X_out


def get_train_stats(X: np.ndarray, numeric_indices: list) -> dict:
    """计算训练集数值特征的统计量（用于离群值生成）。"""
    stats = {}
    for idx in numeric_indices:
        if idx < X.shape[1]:
            col = X[:, idx]
            if not np.issubdtype(col.dtype, np.number):
                continue  # Skip non-numeric columns
            stats[idx] = {
                'p1': float(np.percentile(col, 1)),
                'p99': np.percentile(col, 99),
                'mean': col.mean(),
                'std': col.std(),
            }
    return stats


def compute_all_metrics_dict(y_true, y_pred, y_prob) -> dict:
    """计算分类指标字典。"""
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        balanced_accuracy_score, roc_auc_score
    )
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
    }
    if y_prob is not None:
        try:
            metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
        except Exception:
            metrics['roc_auc'] = np.nan
    return metrics


def main():
    global logger

    run_id = get_run_id("robustness")
    output_dir = get_results_path("metrics")
    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = get_results_path("logs", f"{run_id}.log")
    logger = setup_logging("robustness", log_file=log_file)
    logger.info(f"Run ID: {run_id}")
    logger.info(f"Start time: {datetime.now().isoformat()}")

    # 加载数据
    logger.info("Loading raw data...")
    X, y = load_raw_data()
    logger.info(f"Raw data: {len(X):,} samples")

    # 确定数值特征索引（来自训练后的预处理）
    from src.data import NUMERIC_FEATURES
    numeric_cols = NUMERIC_FEATURES  # ['signalStrength', 'distance', ...]

    all_records = []
    start_time = time.time()

    for seed in range(N_SEEDS):
        set_global_seed(seed)
        logger.info(f"\n=== Seed: {seed} ===")

        X_sample, y_sample = create_experiment_sample(X, y, n_samples=SAMPLE_SIZE, fault_rate=0.2, random_state=seed)
        X_train, X_test, y_train, y_test = stratified_train_test_split(X_sample, y_sample, test_size=TEST_SIZE, random_state=seed)

        for model_name in MODELS:
            logger.info(f"\n  Model: {model_name}")

            # Use StandardPreprocessor for ALL models (ensures numeric data for perturbation)
            # TabPFN can handle encoded data, tree models expect numeric
            prep_type = "standard"
            preprocessor = PreprocessingPipeline.for_model("CatBoost")  # StandardPreprocessor
            X_train_proc = preprocessor.fit_transform(X_train)
            X_test_proc = preprocessor.transform(X_test)

            # Convert to float64 numpy array (StandardPreprocessor returns float64)
            if isinstance(X_train_proc, pd.DataFrame):
                X_tr_np = np.asarray(X_train_proc.values, dtype=np.float64)
                X_te_np = np.asarray(X_test_proc.values, dtype=np.float64)
            else:
                X_tr_np = np.asarray(X_train_proc, dtype=np.float64)
                X_te_np = np.asarray(X_test_proc, dtype=np.float64)

            # 数值特征索引（StandardPreprocessor puts numeric cols first, then categorical)
            n_numeric = len(numeric_cols)
            numeric_indices = list(range(n_numeric))

            model = create_model(model_name, device='cpu')
            model.fit(X_tr_np, y_train.values)
            logger.info(f"    Model trained.")

            # === 干净基线 ===
            y_pred = model.predict(X_te_np)
            y_prob = model.predict_proba(X_te_np)[:, 1]
            baseline = compute_all_metrics_dict(y_test.values, y_pred, y_prob)
            baseline['perturbation'] = 'none'
            baseline['perturbation_level'] = 0.0
            baseline.update({
                "run_id": run_id, "model": model_name, "seed": seed,
                "preprocessing": prep_type, "n_train": len(X_tr_np), "n_test": len(X_te_np),
            })
            all_records.append(baseline)
            logger.info(f"    Baseline: F1={baseline['f1']:.4f}")

            # === 高斯噪声 ===
            for sigma in NOISE_LEVELS[1:]:
                X_noisy = apply_gaussian_noise(X_te_np, sigma, numeric_indices)
                y_pred = model.predict(X_noisy)
                y_prob = model.predict_proba(X_noisy)[:, 1]
                metrics = compute_all_metrics_dict(y_test.values, y_pred, y_prob)
                metrics['perturbation'] = 'gaussian_noise'
                metrics['perturbation_level'] = sigma
                metrics.update({
                    "run_id": run_id, "model": model_name, "seed": seed,
                    "preprocessing": prep_type, "n_train": len(X_tr_np), "n_test": len(X_te_np),
                })
                all_records.append(metrics)
                retention = metrics['f1'] / baseline['f1'] if baseline['f1'] > 0 else 0
                logger.info(f"    Gaussian σ={sigma}: F1={metrics['f1']:.4f} (retention={retention:.3f})")

            # === Missing dropout ===
            for rate in MISSING_LEVELS[1:]:
                X_masked = apply_missing_dropout(X_te_np, rate, numeric_indices)
                y_pred = model.predict(X_masked)
                y_prob = model.predict_proba(X_masked)[:, 1]
                metrics = compute_all_metrics_dict(y_test.values, y_pred, y_prob)
                metrics['perturbation'] = 'missing_dropout'
                metrics['perturbation_level'] = rate
                metrics.update({
                    "run_id": run_id, "model": model_name, "seed": seed,
                    "preprocessing": prep_type, "n_train": len(X_tr_np), "n_test": len(X_te_np),
                })
                all_records.append(metrics)
                retention = metrics['f1'] / baseline['f1'] if baseline['f1'] > 0 else 0
                logger.info(f"    Missing {rate:.0%}: F1={metrics['f1']:.4f} (retention={retention:.3f})")

            # === Outlier injection ===
            train_stats = get_train_stats(X_tr_np, numeric_indices)
            for rate in OUTLIER_LEVELS[1:]:
                X_out = apply_outliers(X_te_np, rate, train_stats, numeric_indices)
                y_pred = model.predict(X_out)
                y_prob = model.predict_proba(X_out)[:, 1]
                metrics = compute_all_metrics_dict(y_test.values, y_pred, y_prob)
                metrics['perturbation'] = 'outlier'
                metrics['perturbation_level'] = rate
                metrics.update({
                    "run_id": run_id, "model": model_name, "seed": seed,
                    "preprocessing": prep_type, "n_train": len(X_tr_np), "n_test": len(X_te_np),
                })
                all_records.append(metrics)
                retention = metrics['f1'] / baseline['f1'] if baseline['f1'] > 0 else 0
                logger.info(f"    Outlier {rate:.0%}: F1={metrics['f1']:.4f} (retention={retention:.3f})")

    # 保存
    results_df = pd.DataFrame(all_records)
    output_path = output_dir / f"robustness_{run_id}.csv"
    results_df.to_csv(output_path, index=False)
    logger.info(f"\nResults saved to: {output_path}")

    # 汇总
    logger.info("\n" + "=" * 60)
    logger.info("Robustness Summary (retention rate = F1_noise / F1_clean)")
    logger.info("=" * 60)
    for model_name in MODELS:
        logger.info(f"\n  {model_name}:")
        for pert in ['gaussian_noise', 'missing_dropout', 'outlier']:
            subset = results_df[(results_df['model'] == model_name) & (results_df['perturbation'] == pert)]
            if len(subset) > 0:
                for level in [0.05, 0.20]:
                    lvl_df = subset[subset['perturbation_level'] == level]
                    if len(lvl_df) > 0:
                        mean_ret = (lvl_df['f1'] / baseline['f1']).mean() if baseline['f1'] > 0 else 0
                        logger.info(f"    {pert} {level:.0%}: retention={mean_ret:.4f}")

    logger.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
