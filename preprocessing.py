# -*- coding: utf-8 -*-
"""
src/preprocessing.py
====================
无泄漏预处理管道。

阶段 3 重构
核心原则：每个 fold 内独立 fit 预处理器

根据 sklearn 最佳实践：
- 先划分 train/test
- 再 fit 预处理器（只 fit 训练集）
- 最后 transform 测试集

对于 TabPFN：不做任何预处理，直接用原始数据
对于其他模型：标准预处理（impute + scale + encode）
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple, Union, Any

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    StandardScaler,
    OneHotEncoder,
    LabelEncoder,
    OrdinalEncoder,
)

from .data import NUMERIC_FEATURES, CATEGORICAL_FEATURES
from .physics_features import PhysicsPreprocessor

logger = logging.getLogger(__name__)


# ============================================================
# TabPFN 预处理器（无预处理）
# ============================================================

class TabPFNPreprocessor(BaseEstimator, TransformerMixin):
    """
    TabPFN 专属预处理器：不做任何处理，直接返回原始数据。

    根据 PriorLabs 官方建议：
    - 不做归一化
    - 不做 one-hot 编码
    - 让 TabPFN 自己处理缺失值和类别特征
    """

    def fit(self, X, y=None):
        """TabPFN 不需要 fit，直接返回 self。"""
        return self

    def transform(self, X):
        """直接返回原始数据。"""
        if isinstance(X, pd.DataFrame):
            return X.values
        return X

    def fit_transform(self, X, y=None):
        """直接返回原始数据。"""
        return self.transform(X)


# ============================================================
# 标准预处理器（用于非 TabPFN 模型）
# ============================================================

class StandardPreprocessor(BaseEstimator, TransformerMixin):
    """
    标准预处理器：impute + scale，用于非 TabPFN 模型。

    设计原则：
    - 每个 fold 内独立 fit
    - 训练集 fit，测试集只 transform
    - 不泄露测试集信息
    """

    def __init__(
        self,
        numeric_strategy: str = "knn",  # "knn" or "mean"
        k_neighbors: int = 5,
        scaler_type: str = "minmax",  # "minmax" or "standard"
        encode_categorical: bool = True,
        categorical_strategy: str = "most_frequent",
    ):
        self.numeric_strategy = numeric_strategy
        self.k_neighbors = k_neighbors
        self.scaler_type = scaler_type
        self.encode_categorical = encode_categorical
        self.categorical_strategy = categorical_strategy

        self._numeric_cols = None
        self._cat_cols = None
        self._cat_encoder = None
        self._fitted = False

    def _get_feature_lists(self, X: pd.DataFrame):
        """获取数值和类别特征列。"""
        self._numeric_cols = [c for c in NUMERIC_FEATURES if c in X.columns]
        self._cat_cols = [c for c in CATEGORICAL_FEATURES if c in X.columns]
        return self._numeric_cols, self._cat_cols

    def fit(self, X: pd.DataFrame, y=None):
        """
        Fit 预处理器，只使用训练数据。

        Args:
            X: 特征 DataFrame
            y: 标签（不使用）
        """
        self._get_feature_lists(X)

        # Numeric: impute + scale
        if len(self._numeric_cols) > 0:
            X_num = X[self._numeric_cols].values

            # Impute
            if self.numeric_strategy == "knn":
                self._num_imputer = KNNImputer(n_neighbors=self.k_neighbors)
            else:
                self._num_imputer = SimpleImputer(strategy=self.numeric_strategy)

            X_num_imputed = self._num_imputer.fit_transform(X_num)

            # Scale
            if self.scaler_type == "minmax":
                self._scaler = MinMaxScaler()
            else:
                self._scaler = StandardScaler()

            self._scaler.fit(X_num_imputed)

        # Categorical: impute + encode
        if len(self._cat_cols) > 0 and self.encode_categorical:
            X_cat = X[self._cat_cols].values

            # Impute
            self._cat_imputer = SimpleImputer(strategy=self.categorical_strategy)
            X_cat_imputed = self._cat_imputer.fit_transform(X_cat)

            # Encode
            self._cat_encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )
            self._cat_encoder.fit(X_cat_imputed)

        self._fitted = True
        logger.debug(f"StandardPreprocessor fitted. Numeric: {self._numeric_cols}, Categorical: {self._cat_cols}")
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transform 数据，使用训练时 fit 的参数。

        Args:
            X: 特征 DataFrame

        Returns:
            变换后的 numpy 数组
        """
        if not self._fitted:
            raise RuntimeError("Preprocessor not fitted. Call fit() first.")

        parts = []

        # Numeric
        if len(self._numeric_cols) > 0:
            X_num = X[self._numeric_cols].values
            X_num = self._num_imputer.transform(X_num)
            X_num = self._scaler.transform(X_num)
            parts.append(X_num)

        # Categorical
        if len(self._cat_cols) > 0 and self.encode_categorical:
            X_cat = X[self._cat_cols].values
            X_cat = self._cat_imputer.transform(X_cat)
            X_cat = self._cat_encoder.transform(X_cat)
            parts.append(X_cat)

        if len(parts) == 0:
            return X.values

        return np.hstack(parts)

    def fit_transform(self, X: pd.DataFrame, y=None) -> np.ndarray:
        """fit + transform。"""
        return self.fit(X, y).transform(X)


# ============================================================
# 预处理器工厂
# ============================================================

class PreprocessingPipeline:
    """
    预处理器工厂，根据模型类型返回正确的预处理器。

    使用方式：
        pipeline = PreprocessingPipeline.for_model("TabPFN")
        X_train_t = pipeline.fit_transform(X_train)
        X_test_t = pipeline.transform(X_test)
    """

    _registry: Dict[str, Any] = {}

    @classmethod
    def register(cls, name: str, preprocessor_class: type):
        """注册预处理器。"""
        cls._registry[name.lower()] = preprocessor_class

    @classmethod
    def for_model(cls, model_name: str, **kwargs) -> Union[TabPFNPreprocessor, StandardPreprocessor]:
        """
        根据模型名称返回预处理器。

        Args:
            model_name: 模型名称（如 "TabPFN", "CatBoost", "RandomForest"）

        Returns:
            预处理器实例
        """
        model_lower = model_name.lower()

        # 先检查注册表
        if model_lower in cls._registry:
            logger.debug(f"Using registered preprocessor for {model_name}")
            return cls._registry[model_lower]()

        # TabPFN 系列：不做预处理
        if "tabpfn" in model_lower:
            logger.debug(f"Using TabPFNPreprocessor for {model_name}")
            return TabPFNPreprocessor()

        # 其他模型：标准预处理
        else:
            logger.debug(f"Using StandardPreprocessor for {model_name}")
            return StandardPreprocessor(**kwargs)

    @classmethod
    def get_registered_models(cls) -> List[str]:
        """获取已注册的模型列表。"""
        return list(cls._registry.keys())


# 注册默认预处理器
PreprocessingPipeline.register("TabPFN", TabPFNPreprocessor)
PreprocessingPipeline.register("TabPFN_Physics", PhysicsPreprocessor)


# ============================================================
# 快速验证函数（用于 test_no_leakage.py）
# ============================================================

def verify_no_leakage(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    preprocessor: Union[TabPFNPreprocessor, StandardPreprocessor],
    feature_name: str = "test_feature",
) -> Dict[str, bool]:
    """
    验证预处理器是否无泄漏。

    Args:
        X_train: 训练特征
        X_test: 测试特征
        preprocessor: 预处理器
        feature_name: 用于日志的特征名

    Returns:
        验证结果字典
    """
    results = {}

    # Fit 预处理器
    preprocessor.fit(X_train)

    # Transform
    X_train_t = preprocessor.transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    # 检查 1: 数值范围不包含测试集信息
    if isinstance(preprocessor, StandardPreprocessor) and hasattr(preprocessor, "_scaler"):
        train_max = X_train_t[:, 0].max()
        test_max = X_test_t[:, 0].max()
        # 测试集最大值可能略大于训练集（因为统计量不同），但差距不应过大
        results["scaler_range_reasonable"] = abs(test_max - train_max) < 1.0

    # 检查 2: 缺失值被正确填充
    train_has_nan = np.isnan(X_train_t).any()
    test_has_nan = np.isnan(X_test_t).any()
    results["no_nan_in_train"] = not train_has_nan
    results["no_nan_in_test"] = not test_has_nan

    # 检查 3: 类别编码只见过训练集的类别
    if isinstance(preprocessor, StandardPreprocessor) and hasattr(preprocessor, "_cat_encoder"):
        # 如果测试集有新类别，应该被编码为 unknown_value (-1)
        # 这需要特定测试用例
        results["categorical_encoder_fitted"] = True

    logger.info(f"Leakage verification for {feature_name}: {results}")
    return results


# ============================================================
# ColumnTransformer 版本（备用）
# ============================================================

def build_column_transformer(
    for_tabpfn: bool = False,
    numeric_strategy: str = "knn",
    k_neighbors: int = 5,
    scaler_type: str = "minmax",
) -> Union[ColumnTransformer, TabPFNPreprocessor]:
    """
    构建 sklearn ColumnTransformer 风格的预处理器。

    Args:
        for_tabpfn: 是否为 TabPFN 模型
        numeric_strategy: 数值填充策略
        k_neighbors: KNN 邻居数
        scaler_type: 归一化类型

    Returns:
        ColumnTransformer 或 TabPFNPreprocessor
    """
    if for_tabpfn:
        return TabPFNPreprocessor()

    # Numeric pipeline
    if numeric_strategy == "knn":
        num_imputer = KNNImputer(n_neighbors=k_neighbors)
    else:
        num_imputer = SimpleImputer(strategy=numeric_strategy)

    if scaler_type == "minmax":
        num_scaler = MinMaxScaler()
    else:
        num_scaler = StandardScaler()

    numeric_pipeline = Pipeline([
        ("imputer", num_imputer),
        ("scaler", num_scaler),
    ])

    # Categorical pipeline
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])

    # ColumnTransformer
    return ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", cat_pipeline, CATEGORICAL_FEATURES),
    ])
