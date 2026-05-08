#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
scripts/05_run_ood.py
=======================
OOD（Out-of-Distribution）泛化实验。

三种切分方式：
1. Distance OOD：短距离训练，长距离测试
2. Humidity OOD：低湿训练，高湿测试
3. FiberType LOGO：留一种 fiberType 作为 OOD 测试

运行：
    python scripts/05_run_ood.py
"""

import sys
import os
import time
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd

# Allow TabPFN to use >1000 samples on CPU (needed for OOD splits)
os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")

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
MODELS = ["TabPFN", "CatBoost", "LightGBM", "RandomForest", "XGBoost"]


def compute_all_metrics_dict(y_true, y_pred, y_prob) -> Dict:
    """计算所有指标，返回字典。"""
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        balanced_accuracy_score, roc_auc_score, matthews_corrcoef,
        confusion_matrix
    )
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }
    if y_prob is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    g_mean = np.sqrt((tp / (tp + fn)) * specificity) if (tp + fn) > 0 and (tn + fp) > 0 else 0
    metrics["g_mean"] = g_mean
    metrics["specificity"] = specificity
    return metrics


def split_distance_ood(X: pd.DataFrame, y: pd.Series, threshold_km: float = 30.0) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Distance OOD 划分：训练集用短距离，测试集用长距离。
    """
    mask_train = X["distance"] < threshold_km
    mask_test = X["distance"] >= threshold_km
    X_train = X[mask_train].reset_index(drop=True)
    y_train = y[mask_train].reset_index(drop=True)
    X_test = X[mask_test].reset_index(drop=True)
    y_test = y[mask_test].reset_index(drop=True)
    return X_train, X_test, y_train, y_test


def split_humidity_ood(X: pd.DataFrame, y: pd.Series, threshold_rh: float = 60.0) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Humidity OOD 划分：训练集用低湿，测试集用高湿。
    """
    mask_train = X["humidity"] < threshold_rh
    mask_test = X["humidity"] >= threshold_rh
    X_train = X[mask_train].reset_index(drop=True)
    y_train = y[mask_train].reset_index(drop=True)
    X_test = X[mask_test].reset_index(drop=True)
    y_test = y[mask_test].reset_index(drop=True)
    return X_train, X_test, y_train, y_test


def split_fiber_type_ood(X: pd.DataFrame, y: pd.Series, holdout_type: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    FiberType LOGO 划分：留一种 fiberType 作为 OOD 测试。
    """
    mask_train = X["fiberType"] != holdout_type
    mask_test = X["fiberType"] == holdout_type
    X_train = X[mask_train].reset_index(drop=True)
    y_train = y[mask_train].reset_index(drop=True)
    X_test = X[mask_test].reset_index(drop=True)
    y_test = y[mask_test].reset_index(drop=True)
    return X_train, X_test, y_train, y_test


def run_ood_experiment(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    seed: int,
    run_id: str,
    ood_type: str,
) -> Dict:
    """对单个模型运行 OOD 实验。"""
    set_global_seed(seed)

    prep_type = get_preprocessing_type(model_name)
    preprocessor = PreprocessingPipeline.for_model(model_name)
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    if is_tabpfn_model(model_name):
        if isinstance(X_train_proc, pd.DataFrame):
            X_train_proc = X_train_proc.values
        if isinstance(X_test_proc, pd.DataFrame):
            X_test_proc = X_test_proc.values

    model = create_model(model_name, device='cpu')
    model.fit(X_train_proc, y_train.values)

    y_pred = model.predict(X_test_proc)
    try:
        y_prob = model.predict_proba(X_test_proc)[:, 1]
    except Exception:
        y_prob = y_pred

    metrics = compute_all_metrics_dict(y_test.values, y_pred, y_prob)

    record = {
        "run_id": run_id,
        "ood_type": ood_type,
        "model": model_name,
        "seed": seed,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "preprocessing": prep_type,
    }
    record.update(metrics)
    return record


def main():
    global logger

    run_id = get_run_id("ood")
    output_dir = get_results_path("metrics")
    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = get_results_path("logs", f"{run_id}.log")
    logger = setup_logging("ood", log_file=log_file)
    logger.info(f"Run ID: {run_id}")
    logger.info(f"Start time: {datetime.now().isoformat()}")

    # 加载数据
    logger.info("Loading raw data...")
    X, y = load_raw_data()
    logger.info(f"Raw data: {len(X):,} samples")

    # 检查各 fiberType 的样本数（决定哪些可用于 LOGO）
    ft_counts = X["fiberType"].value_counts()
    logger.info(f"\nFiberType distribution:\n{ft_counts}")
    available_types = ft_counts[ft_counts >= 50].index.tolist()
    logger.info(f"FiberTypes with >= 50 samples: {available_types}")

    all_records = []
    start_time = time.time()

    # ===== 1. Distance OOD =====
    logger.info("\n" + "=" * 50)
    logger.info("Experiment 1: Distance OOD")
    logger.info("=" * 50)

    for seed in range(N_SEEDS):
        set_global_seed(seed)
        X_sample, y_sample = create_experiment_sample(X, y, n_samples=SAMPLE_SIZE * 3, fault_rate=0.2, random_state=seed)

        X_tr, X_te, y_tr, y_te = split_distance_ood(X_sample, y_sample)
        logger.info(f"  seed={seed}: train={len(X_tr)}, test={len(X_te)}")

        for model_name in MODELS:
            try:
                record = run_ood_experiment(
                    model_name, X_tr, y_tr, X_te, y_te,
                    seed, run_id, ood_type="distance"
                )
                all_records.append(record)
                logger.info(f"    {model_name}: F1={record['f1']:.4f}, AUC={record.get('roc_auc', 0):.4f}")
            except Exception as e:
                import traceback
                logger.error(f"  Error {model_name}: {e}")
                all_records.append({"run_id": run_id, "ood_type": "distance", "model": model_name, "seed": seed, "error": str(e)})

    # ===== 2. Humidity OOD =====
    logger.info("\n" + "=" * 50)
    logger.info("Experiment 2: Humidity OOD")
    logger.info("=" * 50)

    for seed in range(N_SEEDS):
        set_global_seed(seed)
        X_sample, y_sample = create_experiment_sample(X, y, n_samples=SAMPLE_SIZE * 3, fault_rate=0.2, random_state=seed)

        X_tr, X_te, y_tr, y_te = split_humidity_ood(X_sample, y_sample)
        logger.info(f"  seed={seed}: train={len(X_tr)}, test={len(X_te)}")

        for model_name in MODELS:
            try:
                record = run_ood_experiment(
                    model_name, X_tr, y_tr, X_te, y_te,
                    seed, run_id, ood_type="humidity"
                )
                all_records.append(record)
                logger.info(f"    {model_name}: F1={record['f1']:.4f}, AUC={record.get('roc_auc', 0):.4f}")
            except Exception as e:
                import traceback
                logger.error(f"  Error {model_name}: {e}")
                all_records.append({"run_id": run_id, "ood_type": "humidity", "model": model_name, "seed": seed, "error": str(e)})

    # ===== 3. FiberType LOGO =====
    logger.info("\n" + "=" * 50)
    logger.info("Experiment 3: FiberType LOGO")
    logger.info("=" * 50)

    for holdout_type in available_types[:3]:  # 最多 3 种
        for seed in range(N_SEEDS):
            set_global_seed(seed)
            # LOGO 需要足够大的全量采样
            X_sample, y_sample = create_experiment_sample(X, y, n_samples=min(SAMPLE_SIZE * 4, len(X)), fault_rate=0.2, random_state=seed)

            try:
                X_tr, X_te, y_tr, y_te = split_fiber_type_ood(X_sample, y_sample, holdout_type)
            except Exception as e:
                logger.warning(f"  Skipping {holdout_type}: {e}")
                continue

            if len(X_te) < 20:
                logger.warning(f"  Skipping {holdout_type}: test set too small ({len(X_te)} samples)")
                continue

            logger.info(f"  Holdout={holdout_type}, seed={seed}: train={len(X_tr)}, test={len(X_te)}")

            for model_name in MODELS:
                try:
                    record = run_ood_experiment(
                        model_name, X_tr, y_tr, X_te, y_te,
                        seed, run_id, ood_type=f"fiber_type_{holdout_type}"
                    )
                    all_records.append(record)
                    logger.info(f"    {model_name}: F1={record['f1']:.4f}, AUC={record.get('roc_auc', 0):.4f}")
                except Exception as e:
                    import traceback
                    logger.error(f"  Error {model_name}: {e}")
                    all_records.append({"run_id": run_id, "ood_type": f"fiber_type_{holdout_type}", "model": model_name, "seed": seed, "error": str(e)})

    # 保存结果
    results_df = pd.DataFrame(all_records)
    output_path = output_dir / f"ood_{run_id}.csv"
    results_df.to_csv(output_path, index=False)
    logger.info(f"\nResults saved to: {output_path}")

    # 汇总
    logger.info("\n" + "=" * 60)
    logger.info("OOD Results Summary")
    logger.info("=" * 60)
    for ood_type in results_df["ood_type"].unique():
        subset = results_df[results_df["ood_type"] == ood_type]
        logger.info(f"\n  {ood_type} (n_test={subset['n_test'].mean():.0f}):")
        for model_name in MODELS:
            m_subset = subset[subset["model"] == model_name]
            if len(m_subset) > 0 and "f1" in m_subset.columns:
                mean_f1 = m_subset["f1"].mean()
                mean_auc = m_subset.get("roc_auc", pd.Series([0])).mean()
                logger.info(f"    {model_name:16s}: F1={mean_f1:.4f}, AUC={mean_auc:.4f}")

    logger.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
