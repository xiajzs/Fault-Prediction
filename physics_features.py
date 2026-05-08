# -*- coding: utf-8 -*-
"""
src/physics_features.py
=======================
物理特征工程模块。

阶段 5 创新 B
依据：修改建议.md §3.4 创新方案 B

功能：
- 从 configs/physics.yaml 加载物理常数和派生特征定义
- 计算派生物理特征（attenuation_proxy, dispersion_risk, 等）
- 与 StandardPreprocessor 集成生成增强特征集
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, TransformerMixin

logger = logging.getLogger(__name__)


# ============================================================
# 物理常数（ITU-T G.652 标准）
# ============================================================

FIBER_ATTENUATION_1550NM = 0.20  # dB/km
FIBER_ATTENUATION_1310NM = 0.32  # dB/km
LONG_HAUL_THRESHOLD_KM = 80
OH_ABSORPTION_THRESHOLD_PCT = 60
BOLTZMANN_EV_PER_K = 8.617e-5
LASER_ACTIVATION_ENERGY_EV = 0.7
REFERENCE_TEMP_CELSIUS = 25
RX_SENSITIVITY_DBM = -28


# ============================================================
# 物理特征计算
# ============================================================

def compute_physics_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    计算物理派生特征。

    根据 configs/physics.yaml 中定义的公式计算：

    Args:
        X: 原始特征 DataFrame

    Returns:
        添加了物理特征的 DataFrame
    """
    X_phys = X.copy()

    # 从 wavelength 判断衰减系数
    # 假设 1550nm 用低衰减系数，1310nm 用高衰减系数
    # 如果没有 wavelength 列，使用默认值 0.20
    if "wavelength" in X.columns:
        # 简化：短波长用 1310nm 衰减系数，长波长用 1550nm
        # 实际应该根据具体值判断
        alpha = X["wavelength"].apply(
            lambda w: FIBER_ATTENUATION_1310NM if w < 1400 else FIBER_ATTENUATION_1550NM
        )
    else:
        alpha = FIBER_ATTENUATION_1550NM

    # 1. 累计衰减 Proxy: attenuation_coef * distance
    if "distance" in X.columns and "signalStrength" in X.columns:
        X_phys["attenuation_proxy"] = alpha * X["distance"]
    else:
        X_phys["attenuation_proxy"] = 0.0

    # 2. 色散风险: frequency * distance * wavelength^2
    if all(c in X.columns for c in ["frequency", "distance", "wavelength"]):
        X_phys["dispersion_risk"] = (
            X["frequency"] * X["distance"] * (X["wavelength"] ** 2) / 1e12
        )  # 归一化避免数值过大
    else:
        X_phys["dispersion_risk"] = 0.0

    # 3. OSNR Proxy: signalStrength / log(distance + 1)
    if "signalStrength" in X.columns and "distance" in X.columns:
        X_phys["osnr_proxy"] = X["signalStrength"] / np.log1p(X["distance"])
    else:
        X_phys["osnr_proxy"] = 0.0

    # 4. 湿度-距离交互（微弯耦合）: humidity * distance * indicator(humidity > 60)
    if all(c in X.columns for c in ["humidity", "distance"]):
        X_phys["humidity_distance_interact"] = (
            X["humidity"] * X["distance"] * (X["humidity"] > OH_ABSORPTION_THRESHOLD_PCT).astype(float)
        )
    else:
        X_phys["humidity_distance_interact"] = 0.0

    # 5. 热老化 Arrhenius: exp(-Ea / (kboltzmann * (temperature + 273.15)))
    if "temperature" in X.columns:
        X_phys["thermal_aging"] = np.exp(
            -LASER_ACTIVATION_ENERGY_EV / (BOLTZMANN_EV_PER_K * (X["temperature"] + 273.15))
        )
    else:
        X_phys["thermal_aging"] = np.exp(-LASER_ACTIVATION_ENERGY_EV / (BOLTZMANN_EV_PER_K * 298.15))

    # 6. 长距离指示: distance > 80km
    if "distance" in X.columns:
        X_phys["is_long_haul"] = (X["distance"] > LONG_HAUL_THRESHOLD_KM).astype(float)
    else:
        X_phys["is_long_haul"] = 0.0

    # 7. 高速传输指示: frequency > 某个阈值
    if "frequency" in X.columns:
        # 使用中位数作为阈值（基于训练集）
        freq_median = X["frequency"].median()
        X_phys["is_high_speed"] = (X["frequency"] > freq_median).astype(float)
    else:
        X_phys["is_high_speed"] = 0.0

    # 8. 接收功率裕度: signalStrength - sensitivity_threshold
    if "signalStrength" in X.columns:
        X_phys["rx_power_margin"] = X["signalStrength"] - RX_SENSITIVITY_DBM
    else:
        X_phys["rx_power_margin"] = 0.0

    # 9. 非线性效应风险: signalStrength^2 * distance
    if "signalStrength" in X.columns and "distance" in X.columns:
        # 归一化 signalStrength（假设范围 -30 到 0 dBm）
        signal_norm = (X["signalStrength"] + 30) / 30  # 归一化到 0-1
        X_phys["nonlinear_risk"] = signal_norm ** 2 * X["distance"] / 100  # 归一化
    else:
        X_phys["nonlinear_risk"] = 0.0

    return X_phys


# ============================================================
# 物理特征预处理器
# ============================================================

class PhysicsPreprocessor(BaseEstimator, TransformerMixin):
    """
    物理特征预处理器：计算派生物理特征 + 标准预处理。

    用于 TabPFN_Physics 模型。
    """

    def __init__(
        self,
        numeric_strategy: str = "knn",
        k_neighbors: int = 5,
        scaler_type: str = "minmax",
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
        self._physics_cols = None
        self._fitted = False

    def fit(self, X: pd.DataFrame, y=None):
        """
        Fit 预处理器。

        Args:
            X: 特征 DataFrame
            y: 标签（不使用）
        """
        from sklearn.impute import SimpleImputer, KNNImputer
        from sklearn.preprocessing import MinMaxScaler, StandardScaler, OrdinalEncoder

        # 计算物理特征
        X_with_physics = compute_physics_features(X)

        # 确定特征列
        self._numeric_cols = [c for c in X.columns if X[c].dtype in ['int64', 'float64']]
        self._cat_cols = [c for c in X.columns if X[c].dtype == 'object' or c in ['fiberType', 'encoding']]
        self._physics_cols = [c for c in X_with_physics.columns if c not in X.columns]

        all_numeric = self._numeric_cols + self._physics_cols

        # Numeric: impute + scale
        if len(all_numeric) > 0:
            X_num = X_with_physics[all_numeric].values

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

            self._cat_imputer = SimpleImputer(strategy=self.categorical_strategy)
            X_cat_imputed = self._cat_imputer.fit_transform(X_cat)

            self._cat_encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )
            self._cat_encoder.fit(X_cat_imputed)

        self._fitted = True
        logger.debug(f"PhysicsPreprocessor fitted. Numeric: {all_numeric}, Categorical: {self._cat_cols}, Physics: {self._physics_cols}")
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transform 数据。

        Args:
            X: 特征 DataFrame

        Returns:
            变换后的 numpy 数组
        """
        if not self._fitted:
            raise RuntimeError("Preprocessor not fitted. Call fit() first.")

        from sklearn.impute import SimpleImputer, KNNImputer
        from sklearn.preprocessing import MinMaxScaler, StandardScaler, OrdinalEncoder

        # 计算物理特征
        X_with_physics = compute_physics_features(X)

        all_numeric = self._numeric_cols + self._physics_cols
        parts = []

        # Numeric + Physics
        if len(all_numeric) > 0:
            X_num = X_with_physics[all_numeric].values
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


def get_physics_feature_names() -> List[str]:
    """
    获取物理特征名称列表。

    Returns:
        物理特征名称列表
    """
    return [
        "attenuation_proxy",
        "dispersion_risk",
        "osnr_proxy",
        "humidity_distance_interact",
        "thermal_aging",
        "is_long_haul",
        "is_high_speed",
        "rx_power_margin",
        "nonlinear_risk",
    ]


def get_all_feature_names() -> List[str]:
    """
    获取所有特征名称（原始 + 物理）。

    Returns:
        所有特征名称列表
    """
    from .data import NUMERIC_FEATURES, CATEGORICAL_FEATURES
    return NUMERIC_FEATURES + CATEGORICAL_FEATURES + get_physics_feature_names()