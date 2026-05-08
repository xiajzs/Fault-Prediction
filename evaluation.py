# -*- coding: utf-8 -*-
"""
src/evaluation.py
==================
评估指标计算。

阶段 3 重构
指标必须全面，包括：
- 分类指标
- 概率校准指标
- 鲁棒性指标
- 统计显著性
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
    brier_score_loss,
    log_loss,
)

from sklearn.calibration import calibration_curve

logger = logging.getLogger(__name__)


# ============================================================
# 核心分类指标
# ============================================================

def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    prefix: str = "",
) -> Dict[str, float]:
    """
    计算核心分类指标。

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        y_prob: 预测概率（可选，用于 AUC 等）
        prefix: 指标名称前缀

    Returns:
        指标字典
    """
    metrics = {}

    # 基本指标
    metrics[f"{prefix}accuracy"] = accuracy_score(y_true, y_pred)
    metrics[f"{prefix}precision"] = precision_score(y_true, y_pred, zero_division=0)
    metrics[f"{prefix}recall"] = recall_score(y_true, y_pred, zero_division=0)
    metrics[f"{prefix}f1"] = f1_score(y_true, y_pred, zero_division=0)
    metrics[f"{prefix}macro_f1"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
    metrics[f"{prefix}balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred)

    # 概率指标
    if y_prob is not None:
        try:
            metrics[f"{prefix}roc_auc"] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics[f"{prefix}roc_auc"] = np.nan

        try:
            metrics[f"{prefix}brier_score"] = brier_score_loss(y_true, y_prob)
        except ValueError:
            metrics[f"{prefix}brier_score"] = np.nan

    # G-Mean (几何均值)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    g_mean = np.sqrt(sensitivity * specificity) if (sensitivity * specificity) > 0 else 0
    metrics[f"{prefix}g_mean"] = g_mean

    # MCC (Matthews Correlation Coefficient)
    try:
        metrics[f"{prefix}mcc"] = matthews_corrcoef(y_true, y_pred)
    except ValueError:
        metrics[f"{prefix}mcc"] = np.nan

    # Specificity
    metrics[f"{prefix}specificity"] = specificity

    # PPV / NPV
    metrics[f"{prefix}ppv"] = tp / (tp + fp) if (tp + fp) > 0 else 0  # Same as precision
    metrics[f"{prefix}npv"] = tn / (tn + fn) if (tn + fn) > 0 else 0

    # FPR / FNR
    metrics[f"{prefix}fpr"] = fp / (fp + tn) if (fp + tn) > 0 else 0
    metrics[f"{prefix}fnr"] = fn / (fn + tp) if (fn + tp) > 0 else 0

    return metrics


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> pd.Series:
    """
    计算所有指标，返回 pandas Series。

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        y_prob: 预测概率

    Returns:
        包含所有指标的 Series
    """
    metrics = compute_classification_metrics(y_true, y_pred, y_prob)

    # PR-AUC (使用 sklearn 的 average_precision_score)
    try:
        from sklearn.metrics import average_precision_score
        metrics["pr_auc"] = average_precision_score(y_true, y_prob)
    except Exception:
        metrics["pr_auc"] = np.nan

    return pd.Series(metrics)


# ============================================================
# ECE (Expected Calibration Error)
# ============================================================

def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    计算 Expected Calibration Error (ECE)。

    ECE = Σ |B_m| / n * |acc(B_m) - conf(B_m)|

    Args:
        y_true: 真实标签
        y_prob: 预测概率（正类概率）
        n_bins: 分箱数

    Returns:
        ECE 值
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        # 样本在当前 bin 内
        mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])
        # 最后一个 bin 包含右边界
        if i == n_bins - 1:
            mask = (y_prob >= bin_edges[i]) & (y_prob <= bin_edges[i + 1])

        n_bin = mask.sum()
        if n_bin == 0:
            continue

        # bin 内准确率
        acc_bin = (y_true[mask] == (y_prob[mask] >= 0.5)).mean()
        # bin 内平均置信度
        conf_bin = y_prob[mask].mean()

        ece += (n_bin / len(y_true)) * abs(acc_bin - conf_bin)

    return ece


# ============================================================
# 校准曲线
# ============================================================

def compute_calibration_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    计算校准曲线数据。

    Returns:
        (fraction_positives, mean_predicted_value, bin_edges)
    """
    fraction_pos, mean_pred = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy="uniform"
    )
    return fraction_pos, mean_pred, np.linspace(0, 1, n_bins + 1)


# ============================================================
# PR-AUC (Precision-Recall AUC)
# ============================================================

def compute_pr_auc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> float:
    """
    计算 PR-AUC (Area Under Precision-Recall Curve)。

    Args:
        y_true: 真实标签
        y_prob: 预测概率

    Returns:
        PR-AUC 值
    """
    from sklearn.metrics import precision_recall_curve, auc

    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = auc(recall, precision)
    return pr_auc


# ============================================================
# 共形预测指标
# ============================================================

def compute_conformal_metrics(
    y_true: np.ndarray,
    prediction_sets: List[set],
    alpha: float = 0.1,
) -> Dict[str, Any]:
    """
    计算共形预测指标。

    Args:
        y_true: 真实标签
        prediction_sets: 预测集列表，每个是一个集合
        alpha: 目标误判率

    Returns:
        共形预测指标字典
    """
    n = len(y_true)
    n_sets = len(prediction_sets)

    if n != n_sets:
        raise ValueError(f"Length mismatch: {n} vs {n_sets}")

    # Coverage: 真实标签在预测集内的比例
    covered = sum(1 for i, s in enumerate(prediction_sets) if y_true[i] in s)
    coverage = covered / n

    # Average set size
    avg_set_size = np.mean([len(s) for s in prediction_sets])

    # Singleton rate: 单标签预测集的比例
    singletons = sum(1 for s in prediction_sets if len(s) == 1)
    singleton_rate = singletons / n

    # Reject rate: 空集或包含人工复核的比例
    empty = sum(1 for s in prediction_sets if len(s) == 0)
    # "abstain" 定义：空集意味着模型不确定，需要人工
    reject_rate = empty / n

    # Selective accuracy: 非空集样本上的准确率
    non_empty_idx = [i for i, s in enumerate(prediction_sets) if len(s) > 0]
    if len(non_empty_idx) > 0:
        selective_acc = (y_true[non_empty_idx] == [
            list(prediction_sets[i])[0] for i in non_empty_idx
        ]).mean()
    else:
        selective_acc = 0.0

    return {
        "coverage": coverage,
        "avg_set_size": avg_set_size,
        "singleton_rate": singleton_rate,
        "reject_rate": reject_rate,
        "selective_accuracy": selective_acc,
        "n_empty": empty,
        "empirical_coverage": coverage >= (1 - alpha - 0.05),  # 松弛的 coverage 检查
    }


# ============================================================
# 鲁棒性指标
# ============================================================

def compute_robustness_metrics(
    clean_metrics: Dict[str, float],
    perturbed_metrics: Dict[str, float],
) -> Dict[str, float]:
    """
    计算鲁棒性指标。

    Args:
        clean_metrics: 干净数据上的指标
        perturbed_metrics: 扰动数据上的指标

    Returns:
        鲁棒性指标字典
    """
    robustness = {}

    for key in clean_metrics:
        clean_val = clean_metrics.get(key, 0)
        pert_val = perturbed_metrics.get(key, 0)

        if clean_val == 0:
            # 避免除零
            retention = 1.0 if pert_val == 0 else 0.0
        else:
            retention = pert_val / clean_val

        robustness[f"{key}_retention"] = retention
        robustness[f"{key}_degradation"] = clean_val - pert_val

    return robustness


# ============================================================
# 结果记录
# ============================================================

def record_run_result(
    run_id: str,
    model_name: str,
    sample_size: int,
    seed: int,
    metrics: Dict[str, float],
    output_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    记录单次运行结果。

    Args:
        run_id: 实验 ID
        model_name: 模型名称
        sample_size: 样本规模
        seed: 随机种子
        metrics: 指标字典
        output_path: 可选，输出 CSV 路径

    Returns:
        结果 DataFrame
    """
    record = {
        "run_id": run_id,
        "model": model_name,
        "sample_size": sample_size,
        "seed": seed,
    }
    record.update(metrics)

    df = pd.DataFrame([record])

    if output_path:
        df.to_csv(output_path, mode="a", header=not pd.io.common.file_exists(output_path), index=False)

    return df


def aggregate_results(
    df: pd.DataFrame,
    group_cols: List[str] = ["model", "sample_size"],
) -> pd.DataFrame:
    """
    聚合多次运行结果，计算均值和标准差。

    Args:
        df: 包含多次运行结果的 DataFrame
        group_cols: 分组列

    Returns:
        聚合后的 DataFrame
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    agg_dict = {}
    for col in numeric_cols:
        if col not in group_cols:
            agg_dict[col] = ["mean", "std"]

    result = df.groupby(group_cols).agg(agg_dict)
    result.columns = ["_".join(col).strip("_") for col in result.columns.values]
    result = result.reset_index()

    return result
