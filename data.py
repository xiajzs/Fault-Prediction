# -*- coding: utf-8 -*-
"""
src/data.py
===========
数据加载、探索、划分。

阶段 3 重构
核心原则：无泄漏设计

- 原始数据只读
- 不在加载时做预处理
- 预处理在训练循环内每个 fold 独立进行
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .utils import (
    PROJECT_ROOT,
    DATA_RAW_DIR,
    set_global_seed,
    save_csv,
)

logger = logging.getLogger(__name__)


# ============================================================
# 特征列定义
# ============================================================

NUMERIC_FEATURES = [
    "signalStrength",
    "distance",
    "frequency",
    "temperature",
    "humidity",
    "wavelength",
]

CATEGORICAL_FEATURES = [
    "fiberType",
    "encoding",
]

TEMPORAL_FEATURES = [
    "createDtm",
]

EXCLUDE_COLUMNS = [
    "Unnamed: 0",  # 索引列
    "is_fault",     # 目标变量
    "label",        # 旧代码中的目标列名
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# ============================================================
# 数据加载
# ============================================================

def load_raw_data(
    filepath: Optional[Path] = None,
    target_col: str = "is_fault",
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    加载原始数据。

    Args:
        filepath: 数据文件路径，默认使用 data/train_data.csv
        target_col: 目标列名

    Returns:
        (X, y) 元组
    """
    if filepath is None:
        filepath = DATA_RAW_DIR / "train_data.csv"

    logger.info(f"Loading raw data from: {filepath}")
    df = pd.read_csv(filepath)

    # 清理不需要的列
    for col in EXCLUDE_COLUMNS:
        if col in df.columns and col != target_col:
            df = df.drop(columns=[col])

    # 提取目标变量
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in data. Available columns: {list(df.columns)}")

    y = df[target_col]
    X = df.drop(columns=[target_col])

    logger.info(f"Data loaded: {len(X):,} samples, {len(X.columns)} features")
    logger.info(f"Target distribution: {y.value_counts().to_dict()}")
    logger.info(f"Fault rate: {y.mean():.4f}")

    return X, y


def load_data_info() -> Dict[str, any]:
    """
    加载数据基本信息（不加载完整数据）。

    Returns:
        包含数据信息的字典
    """
    filepath = DATA_RAW_DIR / "train_data.csv"
    df_sample = pd.read_csv(filepath, nrows=1000)

    info = {
        "n_rows_total": sum(1 for _ in open(filepath)) - 1,  # 减 header
        "columns": list(df_sample.columns),
        "dtypes": {col: str(dtype) for col, dtype in df_sample.dtypes.items()},
        "nunique": {col: df_sample[col].nunique() for col in df_sample.columns},
    }

    return info


# ============================================================
# 数据探索
# ============================================================

def explore_data(
    X: pd.DataFrame,
    y: pd.Series,
) -> Dict[str, pd.DataFrame]:
    """
    数据探索分析。

    Args:
        X: 特征 DataFrame
        y: 目标 Series

    Returns:
        包含各类统计的字典
    """
    reports = {}

    # 基本统计
    reports["basic"] = X.describe().T

    # 类别分布
    reports["categorical"] = pd.DataFrame({
        col: X[col].value_counts()
        for col in CATEGORICAL_FEATURES
        if col in X.columns
    })

    # 缺失值
    reports["missing"] = pd.DataFrame({
        "column": X.columns,
        "missing_count": X.isnull().sum().values,
        "missing_pct": (X.isnull().sum() / len(X) * 100).round(2).values,
    })

    # 与目标变量的相关性（数值特征）
    if len(NUMERIC_FEATURES) > 0:
        numeric_X = X[NUMERIC_FEATURES].copy()
        if "signalStrength" not in numeric_X.columns and "distance" not in numeric_X.columns:
            pass
        else:
            corr_with_target = numeric_X.apply(lambda x: x.corr(pd.Series(y, index=x.index)))
            reports["correlation_with_target"] = corr_with_target

    return reports


# ============================================================
# 数据划分（无泄漏）
# ============================================================

def stratified_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    fault_rate: Optional[float] = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    分层训练/测试划分。

    注意：此函数只做数据划分，不做预处理。
    预处理应在划分后、每个 fold 内进行。

    Args:
        X: 特征 DataFrame
        y: 目标 Series
        test_size: 测试集比例
        fault_rate: 目标故障率（用于验证划分是否正确）
        random_state: 随机种子

    Returns:
        (X_train, X_test, y_train, y_test)
    """
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    logger.info(f"Train/Test split: {len(X_train):,}/{len(X_test):,} "
                f"({1-test_size:.0%}/{test_size:.0%})")
    logger.info(f"Train fault rate: {y_train.mean():.4f}, Test fault rate: {y_test.mean():.4f}")

    if fault_rate is not None:
        train_rate = y_train.mean()
        test_rate = y_test.mean()
        if abs(train_rate - fault_rate) > 0.02:
            logger.warning(f"Train fault rate {train_rate:.4f} deviates from expected {fault_rate:.4f}")
        if abs(test_rate - fault_rate) > 0.02:
            logger.warning(f"Test fault rate {test_rate:.4f} deviates from expected {fault_rate:.4f}")

    return X_train, X_test, y_train, y_test


def create_cv_splits(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    shuffle: bool = True,
    random_state: int = 42,
):
    """
    创建交叉验证划分。

    Args:
        X: 特征 DataFrame
        y: 目标 Series
        n_splits: fold 数量
        shuffle: 是否 shuffle
        random_state: 随机种子

    Returns:
        sklearn StratifiedKFold splits
    """
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state,
    )

    splits = list(skf.split(X, y))
    logger.info(f"Created {n_splits}-fold CV splits")

    return splits


# ============================================================
# 分层采样（构建实验子集）
# ============================================================

def create_experiment_sample(
    X: pd.DataFrame,
    y: pd.Series,
    n_samples: int,
    fault_rate: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    创建实验样本子集，保持故障率。

    此函数用于从全量数据中抽取子集进行实验。
    采样在首次划分时进行，之后不再重采样。

    Args:
        X: 特征 DataFrame
        y: 目标 Series
        n_samples: 目标样本数量
        fault_rate: 目标故障率
        random_state: 随机种子

    Returns:
        (X_sample, y_sample)
    """
    set_global_seed(random_state)

    n_fault = int(n_samples * fault_rate)
    n_nonfault = n_samples - n_fault

    fault_idx = y[y == 1].index.tolist()
    nonfault_idx = y[y == 0].index.tolist()

    sampled_fault_idx = np.random.choice(fault_idx, size=min(n_fault, len(fault_idx)), replace=False)
    sampled_nonfault_idx = np.random.choice(nonfault_idx, size=min(n_nonfault, len(nonfault_idx)), replace=False)

    sampled_idx = np.concatenate([sampled_fault_idx, sampled_nonfault_idx])
    np.random.shuffle(sampled_idx)

    X_sample = X.loc[sampled_idx].reset_index(drop=True)
    y_sample = y.loc[sampled_idx].reset_index(drop=True)

    actual_rate = y_sample.mean()
    logger.info(f"Created experiment sample: n={n_samples}, "
                f"fault_rate={actual_rate:.4f} (target: {fault_rate:.4f})")

    return X_sample, y_sample


# ============================================================
# 数据导出（用于调试）
# ============================================================

def export_sample_for_debug(
    X: pd.DataFrame,
    y: pd.Series,
    output_path: Path,
    n_rows: int = 100,
) -> None:
    """
    导出小样本数据用于调试。

    Args:
        X: 特征 DataFrame
        y: 目标 Series
        output_path: 输出路径
        n_rows: 导出行数
    """
    df = X.copy()
    df["is_fault"] = y
    df = df.head(n_rows)

    save_csv(df, output_path)
    logger.info(f"Exported debug sample ({n_rows} rows) to: {output_path}")
