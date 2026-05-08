# -*- coding: utf-8 -*-
"""
src/models.py
=============
模型定义、参数配置、模型工厂。

阶段 3 重构
核心原则：
1. 所有基线模型必须有真实搜索空间（不能单点）
2. 不弱化任何基线模型
3. TabPFN 使用官方推荐：不做预处理

模型清单（结合学术最新动态）：
- LogisticRegression: 线性基线
- SVM: 核方法基线
- RandomForest: 集成树基线
- CatBoost: 梯度提升工业标准
- LightGBM: 梯度提升工业标准
- XGBoost: 梯度提升工业标准
- DeepForest: 深度森林（Cascade Forest）
- TabPFN v2: 表格基础模型（Nature 2025）
- TabPFN v2 + Physics: 物理嵌入
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple, Type, Union

import numpy as np

logger = logging.getLogger(__name__)


# ============================================================
# 模型参数配置（真实搜索空间）
# ============================================================

# 每个非 TabPFN 模型都有多个参数的多个选项
# 这确保了公平的超参数搜索

PARAM_GRIDS: Dict[str, Dict[str, List[Any]]] = {
    "LogisticRegression": {
        "C": [0.01, 0.1, 1.0, 10.0],
        "penalty": ["l2"],
        "solver": ["lbfgs"],
        "max_iter": [1000],
        "class_weight": ["balanced"],
    },

    "SVM": {
        "C": [0.1, 1.0, 10.0],
        "kernel": ["rbf"],
        "gamma": ["scale", "auto"],
        "class_weight": ["balanced"],
    },

    "RandomForest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [5, 10, 15, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2"],
        "class_weight": ["balanced"],
    },

    "CatBoost": {
        "depth": [4, 6, 8],
        "learning_rate": [0.03, 0.05, 0.1],
        "iterations": [300, 500, 1000],
        "l2_leaf_reg": [1, 3, 5],
        "border_count": [32, 128, 254],
        "verbose": [False],
        "thread_count": [-1],
    },

    "LightGBM": {
        "num_leaves": [31, 63, 127],
        "learning_rate": [0.03, 0.05, 0.1],
        "n_estimators": [300, 500],
        "min_child_samples": [10, 20, 30],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "reg_alpha": [0.0, 0.1],
        "reg_lambda": [0.0, 0.1],
        "class_weight": ["balanced"],
    },

    "XGBoost": {
        "max_depth": [4, 6, 8],
        "learning_rate": [0.03, 0.05, 0.1],
        "n_estimators": [300, 500],
        "min_child_weight": [1, 3, 5],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "reg_alpha": [0.0, 0.1],
        "reg_lambda": [0.0, 0.1],
        "eval_metric": ["logloss"],
    },

    "DeepForest": {
        "n_estimators": [100, 200],
        "max_layers": [5, 10, 15],
        "n_trees": [100, 200],
        "max_depth": [None, 10, 15],
        "random_state": [42],
    },

    "TabPFN": {
        # TabPFN 使用默认参数，不做搜索
        "device": ["cpu"],
    },

    "TabPFN_Physics": {
        # TabPFN 使用默认参数，不做搜索
        "device": ["cpu"],
    },
}


# ============================================================
# 模型工厂
# ============================================================

def create_model(model_name: str, **kwargs) -> Any:
    """
    根据模型名称创建模型实例。

    Args:
        model_name: 模型名称（如 "CatBoost", "RandomForest"）
        **kwargs: 额外参数

    Returns:
        模型实例
    """
    model_lower = model_name.lower()

    # TabPFN 系列
    if model_lower in ["tabpfn", "tabpfn_physics"]:
        try:
            from tabpfn import TabPFNClassifier
            # TabPFN v2.0.8: CPU mode handles up to 2000 samples
            return TabPFNClassifier(device=kwargs.get("device", "cpu"))
        except ImportError:
            logger.error("TabPFN not installed. Run: pip install tabpfn>=2.0")
            raise

    # DeepForest
    elif model_lower == "deepforest":
        try:
            from deepforest import CascadeForestClassifier
            return CascadeForestClassifier(
                n_estimators=kwargs.get("n_estimators", 200),
                max_layers=kwargs.get("max_layers", 10),
                n_trees=kwargs.get("n_trees", 200),
                max_depth=kwargs.get("max_depth", None),
                random_state=kwargs.get("random_state", 42),
                n_jobs=kwargs.get("n_jobs", -1),
            )
        except ImportError:
            logger.warning("deep-forest not installed. Falling back to LightGBM.")
            # 降级到 LightGBM
            return create_model("LightGBM", **kwargs)

    # CatBoost
    elif model_lower == "catboost":
        try:
            from catboost import CatBoostClassifier
            return CatBoostClassifier(
                depth=kwargs.get("depth", 6),
                learning_rate=kwargs.get("learning_rate", 0.05),
                iterations=kwargs.get("iterations", 500),
                l2_leaf_reg=kwargs.get("l2_leaf_reg", 3),
                border_count=kwargs.get("border_count", 128),
                verbose=kwargs.get("verbose", False),
                thread_count=kwargs.get("thread_count", -1),
                random_state=kwargs.get("random_state", 42),
            )
        except ImportError:
            logger.error("CatBoost not installed. Run: pip install catboost")
            raise

    # LightGBM
    elif model_lower == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
            return LGBMClassifier(
                num_leaves=kwargs.get("num_leaves", 31),
                learning_rate=kwargs.get("learning_rate", 0.05),
                n_estimators=kwargs.get("n_estimators", 500),
                min_child_samples=kwargs.get("min_child_samples", 20),
                subsample=kwargs.get("subsample", 0.8),
                colsample_bytree=kwargs.get("colsample_bytree", 0.8),
                reg_alpha=kwargs.get("reg_alpha", 0.0),
                reg_lambda=kwargs.get("reg_lambda", 0.0),
                class_weight=kwargs.get("class_weight", "balanced"),
                random_state=kwargs.get("random_state", 42),
                n_jobs=kwargs.get("n_jobs", -1),
                verbose=-1,
            )
        except ImportError:
            logger.error("LightGBM not installed. Run: pip install lightgbm")
            raise

    # XGBoost
    elif model_lower == "xgboost":
        try:
            from xgboost import XGBClassifier
            return XGBClassifier(
                max_depth=kwargs.get("max_depth", 6),
                learning_rate=kwargs.get("learning_rate", 0.05),
                n_estimators=kwargs.get("n_estimators", 500),
                min_child_weight=kwargs.get("min_child_weight", 3),
                subsample=kwargs.get("subsample", 0.8),
                colsample_bytree=kwargs.get("colsample_bytree", 0.8),
                reg_alpha=kwargs.get("reg_alpha", 0.0),
                reg_lambda=kwargs.get("reg_lambda", 0.0),
                eval_metric=kwargs.get("eval_metric", "logloss"),
                random_state=kwargs.get("random_state", 42),
                n_jobs=kwargs.get("n_jobs", -1),
            )
        except ImportError:
            logger.error("XGBoost not installed. Run: pip install xgboost")
            raise

    # RandomForest
    elif model_lower == "randomforest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(
            n_estimators=kwargs.get("n_estimators", 200),
            max_depth=kwargs.get("max_depth", 10),
            min_samples_split=kwargs.get("min_samples_split", 5),
            min_samples_leaf=kwargs.get("min_samples_leaf", 2),
            max_features=kwargs.get("max_features", "sqrt"),
            class_weight=kwargs.get("class_weight", "balanced"),
            random_state=kwargs.get("random_state", 42),
            n_jobs=kwargs.get("n_jobs", -1),
        )

    # SVM
    elif model_lower == "svm":
        from sklearn.svm import SVC
        return SVC(
            C=kwargs.get("C", 1.0),
            kernel=kwargs.get("kernel", "rbf"),
            gamma=kwargs.get("gamma", "scale"),
            class_weight=kwargs.get("class_weight", "balanced"),
            probability=True,
            random_state=kwargs.get("random_state", 42),
        )

    # LogisticRegression
    elif model_lower == "logisticregression":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(
            C=kwargs.get("C", 1.0),
            penalty=kwargs.get("penalty", "l2"),
            solver=kwargs.get("solver", "lbfgs"),
            max_iter=kwargs.get("max_iter", 1000),
            class_weight=kwargs.get("class_weight", "balanced"),
            random_state=kwargs.get("random_state", 42),
            n_jobs=kwargs.get("n_jobs", -1),
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")


# ============================================================
# 模型元信息
# ============================================================

MODEL_INFO: Dict[str, Dict[str, str]] = {
    "LogisticRegression": {
        "name": "Logistic Regression",
        "family": "Linear",
        "description": "线性概率模型，基线方法",
        "preprocessing": "standard",
    },
    "SVM": {
        "name": "Support Vector Machine",
        "family": "Kernel",
        "description": "核方法，擅长非线性分类",
        "preprocessing": "standard",
    },
    "RandomForest": {
        "name": "Random Forest",
        "family": "Ensemble",
        "description": "随机森林，Bagging 集成",
        "preprocessing": "standard",
    },
    "CatBoost": {
        "name": "CatBoost",
        "family": "Gradient Boosting",
        "description": "梯度提升，工业标准",
        "preprocessing": "standard",
    },
    "LightGBM": {
        "name": "LightGBM",
        "family": "Gradient Boosting",
        "description": "梯度提升，轻量快速",
        "preprocessing": "standard",
    },
    "XGBoost": {
        "name": "XGBoost",
        "family": "Gradient Boosting",
        "description": "梯度提升，极致性能",
        "preprocessing": "standard",
    },
    "DeepForest": {
        "name": "Deep Forest / Cascade Forest",
        "family": "Deep Forest",
        "description": "深度森林，自适应层数",
        "preprocessing": "standard",
    },
    "TabPFN": {
        "name": "TabPFN v2",
        "family": "Tabular Foundation Model",
        "description": "表格基础模型（Nature 2025），in-context learning",
        "preprocessing": "none",  # 关键：不做预处理
    },
    "TabPFN_Physics": {
        "name": "TabPFN v2 + Physics",
        "family": "Tabular Foundation Model",
        "description": "TabPFN + 物理嵌入特征",
        "preprocessing": "physics",  # 只加物理特征，不做归一化
    },
}


def get_model_info(model_name: str) -> Dict[str, str]:
    """获取模型元信息。"""
    return MODEL_INFO.get(model_name, {"name": model_name, "description": "Unknown"})


def is_tabpfn_model(model_name: str) -> bool:
    """判断是否为 TabPFN 系列模型。"""
    return "tabpfn" in model_name.lower()


def get_preprocessing_type(model_name: str) -> str:
    """
    获取模型对应的预处理类型。

    Returns:
        "none" (TabPFN), "standard" (其他), "physics" (TabPFN+Physics)
    """
    if "tabpfn_physics" in model_name.lower():
        return "physics"
    elif is_tabpfn_model(model_name):
        return "none"
    else:
        return "standard"


# ============================================================
# 模型列表
# ============================================================

# 默认启用的模型列表
DEFAULT_MODELS = [
    "LogisticRegression",
    "SVM",
    "RandomForest",
    "CatBoost",
    "LightGBM",
    "XGBoost",
    # "DeepForest",  # 可选，如果 deep-forest 安装失败则降级
    "TabPFN",
    "TabPFN_Physics",
]


def validate_model_list(models: List[str]) -> List[str]:
    """
    验证模型列表，移除不可用的模型。

    Args:
        models: 模型名称列表

    Returns:
        清理后的模型列表
    """
    validated = []
    for model_name in models:
        try:
            create_model(model_name)
            validated.append(model_name)
        except Exception as e:
            logger.warning(f"Model {model_name} not available: {e}. Skipping.")
    return validated
