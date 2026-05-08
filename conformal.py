# -*- coding: utf-8 -*-
"""
src/conformal.py
================
共形预测（Conformal Prediction）核心算法。

创新 C：Class-Conditional Conformal Prediction (CCCP)

参考文献：
- Vovk et al., "Algorithmic Learning in a Random World" (foundational)
- Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction" (arXiv:2107.07511)
- Romano et al., "Conformalized Quantile Regression" (NeurIPS 2019)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ============================================================
# Nonconformity Scores
# ============================================================

def nonconformity_score_probability(y_prob: float, y_true: int) -> float:
    """
    基于概率的非一致性分数：s(x, y) = 1 - P(y|x)

    Args:
        y_prob: 预测为正类的概率
        y_true: 真实标签 (0 或 1)

    Returns:
        非一致性分数
    """
    if y_true == 1:
        return 1.0 - y_prob
    else:
        return y_prob


def nonconformity_score_margin(y_prob: float, y_true: int) -> float:
    """
    基于间隔的非一致性分数：s(x, y) = 1 - |2P(y=1|x) - 1|

    适用于二分类的 sign 函数形式。
    """
    margin = 2.0 * y_prob - 1.0  # [-1, 1]
    return 1.0 - abs(margin)


# ============================================================
# Marginal Conformal Prediction
# ============================================================

def compute_marginal_quantile(
    calibration_scores: np.ndarray,
    alpha: float,
) -> float:
    """
    计算 Marginal CP 的 quantile threshold。

    Args:
        calibration_scores: 校准集上的非一致性分数
        alpha: 目标误判率（0.05, 0.10, 0.20）

    Returns:
        分位数阈值 q̂
    """
    n = len(calibration_scores)
    # (n+1)(1-alpha) 分位数
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_level = min(q_level, 1.0)
    q_hat = np.quantile(calibration_scores, q_level)
    return q_hat


def marginal_conformal_predict(
    y_prob: np.ndarray,
    q_hat: float,
) -> List[set]:
    """
    Marginal CP 预测：对每个样本输出预测集。

    Args:
        y_prob: 正类概率数组 (n_samples,)
        q_hat: 分位数阈值

    Returns:
        预测集列表，每个是一个集合
    """
    prediction_sets = []
    for prob in y_prob:
        # s(x, y=0) = prob, s(x, y=1) = 1 - prob
        score_0 = prob
        score_1 = 1.0 - prob

        included = set()
        if score_0 <= q_hat:
            included.add(0)
        if score_1 <= q_hat:
            included.add(1)
        prediction_sets.append(included)

    return prediction_sets


# ============================================================
# Class-Conditional Conformal Prediction (CCCP)
# ============================================================

def compute_class_conditional_quantiles(
    calibration_scores_0: np.ndarray,
    calibration_scores_1: np.ndarray,
    alpha: float,
) -> Tuple[float, float]:
    """
    计算 CCCP 的 class-conditional quantile thresholds。

    Args:
        calibration_scores_0: class=0 样本的非一致性分数
        calibration_scores_1: class=1 样本的非一致性分数
        alpha: 目标误判率

    Returns:
        (q_hat_0, q_hat_1)
    """
    n0 = len(calibration_scores_0)
    n1 = len(calibration_scores_1)

    q_level_0 = np.ceil((n0 + 1) * (1 - alpha)) / n0
    q_level_0 = min(q_level_0, 1.0)
    q_hat_0 = np.quantile(calibration_scores_0, q_level_0)

    q_level_1 = np.ceil((n1 + 1) * (1 - alpha)) / n1
    q_level_1 = min(q_level_1, 1.0)
    q_hat_1 = np.quantile(calibration_scores_1, q_level_1)

    return q_hat_0, q_hat_1


def cccp_predict(
    y_prob: np.ndarray,
    q_hat_0: float,
    q_hat_1: float,
) -> List[set]:
    """
    CCCP 预测：对每个样本输出预测集。

    使用 class-conditional thresholds 分别校准。

    Args:
        y_prob: 正类概率数组
        q_hat_0: class=0 的阈值
        q_hat_1: class=1 的阈值

    Returns:
        预测集列表
    """
    prediction_sets = []
    for prob in y_prob:
        score_0 = prob
        score_1 = 1.0 - prob

        included = set()
        if score_0 <= q_hat_0:
            included.add(0)
        if score_1 <= q_hat_1:
            included.add(1)
        prediction_sets.append(included)

    return prediction_sets


# ============================================================
# Prediction Set Utilities
# ============================================================

def split_train_calibration(
    X_train: np.ndarray,
    y_train: np.ndarray,
    calibration_ratio: float = 0.3,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    将训练集划分为训练部分和校准部分（分层）。

    Args:
        X_train: 训练特征
        y_train: 训练标签
        calibration_ratio: 校准集比例（默认 30%）
        random_state: 随机种子

    Returns:
        (X_tr, X_cal, y_tr, y_cal)
    """
    from sklearn.model_selection import train_test_split

    X_tr, X_cal, y_tr, y_cal = train_test_split(
        X_train, y_train,
        test_size=calibration_ratio,
        stratify=y_train,
        random_state=random_state,
    )
    return X_tr, X_cal, y_tr, y_cal


def compute_calibration_scores(
    y_cal: np.ndarray,
    y_prob_cal: np.ndarray,
    score_type: str = "probability",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算校准集上的非一致性分数（按类分开）。

    Args:
        y_cal: 校准集标签
        y_prob_cal: 校准集预测概率
        score_type: "probability" 或 "margin"

    Returns:
        (scores_class0, scores_class1)
    """
    mask_0 = y_cal == 0
    mask_1 = y_cal == 1

    if score_type == "probability":
        score_fn = nonconformity_score_probability
    else:
        score_fn = nonconformity_score_margin

    scores_0 = np.array([
        score_fn(y_prob_cal[i], y_cal[i])
        for i in range(len(y_cal)) if mask_0[i]
    ])
    scores_1 = np.array([
        score_fn(y_prob_cal[i], y_cal[i])
        for i in range(len(y_cal)) if mask_1[i]
    ])

    return scores_0, scores_1


# ============================================================
# Full CCCP Pipeline
# ============================================================

def run_cccp(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    alpha: float = 0.1,
    calibration_ratio: float = 0.3,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    运行完整的 CCCP 流程。

    Args:
        model: 已训练的模型（支持 predict_proba）
        X_train: 训练特征
        y_train: 训练标签
        X_test: 测试特征
        y_test: 测试标签
        alpha: 目标误判率
        calibration_ratio: 校准集比例
        random_state: 随机种子

    Returns:
        包含所有指标的字典
    """
    from sklearn.model_selection import train_test_split

    # 1. 划分训练/校准
    X_tr, X_cal, y_tr, y_cal = split_train_calibration(
        X_train, y_train,
        calibration_ratio=calibration_ratio,
        random_state=random_state,
    )

    # 2. 在训练部分重新训练
    model_clone = _clone_model(model)
    model_clone.fit(X_tr, y_tr)

    # 3. 校准集预测
    y_prob_cal = model_clone.predict_proba(X_cal)[:, 1]

    # 4. 计算 class-conditional quantile thresholds
    scores_0, scores_1 = compute_calibration_scores(y_cal, y_prob_cal)
    q_hat_0, q_hat_1 = compute_class_conditional_quantiles(scores_0, scores_1, alpha)

    # 5. 测试集预测
    y_prob_test = model_clone.predict_proba(X_test)[:, 1]
    prediction_sets = cccp_predict(y_prob_test, q_hat_0, q_hat_1)

    # 6. 计算指标
    from src.evaluation import compute_conformal_metrics
    metrics = compute_conformal_metrics(y_test, prediction_sets, alpha)
    metrics['q_hat_0'] = q_hat_0
    metrics['q_hat_1'] = q_hat_1
    metrics['n_cal'] = len(y_cal)
    metrics['n_cal_class0'] = len(scores_0)
    metrics['n_cal_class1'] = len(scores_1)

    return metrics


def _clone_model(model):
    """克隆模型（用于重新训练）。"""
    from sklearn.base import clone
    return clone(model)


# ============================================================
# Experiment Runner
# ============================================================

def run_conformal_experiment(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    alphas: List[float] = [0.05, 0.10, 0.20],
    n_seeds: int = 5,
    calibration_ratio: float = 0.3,
) -> List[Dict[str, Any]]:
    """
    运行完整的共形预测实验。

    Args:
        model: 未训练的模型实例
        X_train: 训练特征
        y_train: 训练标签
        X_test: 测试特征
        y_test: 测试标签
        alphas: 测试的 alpha 值列表
        n_seeds: 独立重复次数
        calibration_ratio: 校准集比例

    Returns:
        结果列表
    """
    records = []

    for seed in range(n_seeds):
        for alpha in alphas:
            metrics = run_cccp(
                model=model,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                alpha=alpha,
                calibration_ratio=calibration_ratio,
                random_state=seed,
            )
            record = {
                "seed": seed,
                "alpha": alpha,
                "coverage": metrics['coverage'],
                "avg_set_size": metrics['avg_set_size'],
                "singleton_rate": metrics['singleton_rate'],
                "reject_rate": metrics['reject_rate'],
                "selective_accuracy": metrics['selective_accuracy'],
                "n_cal": metrics['n_cal'],
                "n_cal_class0": metrics['n_cal_class0'],
                "n_cal_class1": metrics['n_cal_class1'],
            }
            records.append(record)

    return records
