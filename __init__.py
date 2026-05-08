# -*- coding: utf-8 -*-
"""
src/
=====
阶段 3 重构后的核心模块

模块结构：
- utils.py      : 全局工具（seed, logging, IO）
- data.py       : 数据加载和划分
- preprocessing.py: 无泄漏预处理管道
- models.py     : 模型工厂和参数配置
- evaluation.py : 评估指标
"""

from .utils import (
    set_global_seed,
    get_run_id,
    setup_logging,
    get_results_path,
    save_csv,
    PROJECT_ROOT,
    CONFIG_DIR,
    DATA_RAW_DIR,
    RESULTS_DIR,
)

from .data import (
    load_raw_data,
    create_experiment_sample,
    stratified_train_test_split,
    create_cv_splits,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)

from .preprocessing import (
    TabPFNPreprocessor,
    StandardPreprocessor,
    PreprocessingPipeline,
    build_column_transformer,
)

from .models import (
    create_model,
    PARAM_GRIDS,
    DEFAULT_MODELS,
    is_tabpfn_model,
    get_preprocessing_type,
    MODEL_INFO,
)

from .evaluation import (
    compute_classification_metrics,
    compute_all_metrics,
    compute_ece,
    compute_conformal_metrics,
    compute_robustness_metrics,
    aggregate_results,
)

__all__ = [
    # utils
    "set_global_seed",
    "get_run_id",
    "setup_logging",
    "get_results_path",
    "save_csv",
    "PROJECT_ROOT",
    "CONFIG_DIR",
    "DATA_RAW_DIR",
    "RESULTS_DIR",
    # data
    "load_raw_data",
    "create_experiment_sample",
    "stratified_train_test_split",
    "create_cv_splits",
    "NUMERIC_FEATURES",
    "CATEGORICAL_FEATURES",
    # preprocessing
    "TabPFNPreprocessor",
    "StandardPreprocessor",
    "PreprocessingPipeline",
    "build_column_transformer",
    # models
    "create_model",
    "PARAM_GRIDS",
    "DEFAULT_MODELS",
    "is_tabpfn_model",
    "get_preprocessing_type",
    "MODEL_INFO",
    # evaluation
    "compute_classification_metrics",
    "compute_all_metrics",
    "compute_ece",
    "compute_conformal_metrics",
    "compute_robustness_metrics",
    "aggregate_results",
]
