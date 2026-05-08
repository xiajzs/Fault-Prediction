#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
scripts/08_run_shap.py
========================
SHAP 可解释性分析（快速版）。

使用 SHAP KernelExplainer + 小样本策略，避免 PermutationExplainer 的超慢问题。
- SHAP 计算: n_samples=10, nsamples=100（极快）
- 背景数据: 5 个样本
- 目标: 展示特征重要性排序和方向

运行：
    python scripts/08_run_shap.py
"""

import sys
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import set_global_seed, get_run_id, setup_logging, get_results_path
from src.data import load_raw_data, create_experiment_sample, stratified_train_test_split
from src.preprocessing import PreprocessingPipeline, StandardPreprocessor
from src.models import create_model

logger = None


def compute_shap_fast(model, X_train: np.ndarray, X_test: np.ndarray,
                       feature_names: list, seed: int = 42) -> dict:
    """
    快速 SHAP 计算。

    使用 KernelExplainer with very small nsamples for speed.
    适用于 TabPFN 等不支持 TreeExplainer 的模型。
    """
    import shap

    np.random.seed(seed)

    # 背景数据: 5 个随机样本
    bg_indices = np.random.choice(len(X_train), min(5, len(X_train)), replace=False)
    background = X_train[bg_indices]

    # 测试数据: 10 个随机样本
    test_indices = np.random.choice(len(X_test), min(10, len(X_test)), replace=False)
    X_sample = X_test[test_indices]

    logger.info(f"SHAP: background={len(background)}, test_samples={len(X_sample)}")

    # 预测函数
    predict_fn = lambda x: model.predict_proba(np.asarray(x, dtype=np.float64))[:, 1]

    # KernelExplainer (通用，但慢)
    explainer = shap.KernelExplainer(predict_fn, background)

    # 少量 nsamples 以保证速度
    shap_values = explainer.shap_values(X_sample, nsamples=100)

    # shap_values 可能是 list（每个类别一个数组）
    if isinstance(shap_values, list):
        # 取正类（class 1）的 SHAP 值
        shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]

    logger.info(f"SHAP computed! shape={shap_values.shape}")

    return {
        "shap_values": np.asarray(shap_values, dtype=np.float64),
        "X_sample": np.asarray(X_sample, dtype=np.float64),
        "feature_names": feature_names,
        "explainer_type": "kernel",
    }


def plot_shap(shap_result: dict, output_dir: Path, model_name: str):
    """生成 SHAP 可视化图。"""
    try:
        import shap
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as e:
        logger.warning(f"Plotting dependencies missing: {e}")
        return

    shap_values = shap_result["shap_values"]
    X_sample = shap_result["X_sample"]
    feature_names = shap_result["feature_names"]

    output_dir.mkdir(parents=True, exist_ok=True)

    # 获取模型预测概率以确定正负类样本
    model = shap_result.get("model", None)
    if model is not None:
        probs = model.predict_proba(np.asarray(X_sample, dtype=np.float64))[:, 1]
    else:
        probs = np.array([0.5] * len(X_sample))

    # 1. Beeswarm plot（全局特征重要性）
    plt.figure(figsize=(10, 8))
    try:
        shap.plots.beeswarm(
            shap.Explanation(
                values=shap_values,
                base_values=np.zeros(len(shap_values)),
                data=X_sample,
                feature_names=feature_names,
            ),
            show=False,
            max_display=15,
        )
        plt.tight_layout()
        plt.savefig(output_dir / "beeswarm.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"  Saved: beeswarm.png")
    except Exception as e:
        logger.warning(f"  Beeswarm failed: {e}")

    # 2. Bar plot（均值绝对值）
    plt.figure(figsize=(10, 6))
    try:
        shap.plots.bar(
            shap.Explanation(
                values=shap_values,
                base_values=np.zeros(len(shap_values)),
                data=X_sample,
                feature_names=feature_names,
            ),
            show=False,
            max_display=15,
        )
        plt.tight_layout()
        plt.savefig(output_dir / "bar.png", dpi=300, bbox_inches='tight')
        plt.close()
        logger.info(f"  Saved: bar.png")
    except Exception as e:
        logger.warning(f"  Bar plot failed: {e}")

    # 3. Waterfall plot（单个正类样本）
    pos_indices = np.where(probs > 0.5)[0]
    if len(pos_indices) > 0:
        idx = pos_indices[0]
        plt.figure(figsize=(10, 6))
        try:
            shap.plots.waterfall(
                shap.Explanation(
                    values=shap_values[idx],
                    base_values=0.0,
                    data=X_sample[idx],
                    feature_names=feature_names,
                ),
                show=False,
                max_display=15,
            )
            plt.tight_layout()
            plt.savefig(output_dir / "waterfall_pos.png", dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"  Saved: waterfall_pos.png")
        except Exception as e:
            logger.warning(f"  Waterfall pos failed: {e}")

    # 4. Waterfall plot（单个负类样本）
    neg_indices = np.where(probs <= 0.5)[0]
    if len(neg_indices) > 0:
        idx = neg_indices[0]
        plt.figure(figsize=(10, 6))
        try:
            shap.plots.waterfall(
                shap.Explanation(
                    values=shap_values[idx],
                    base_values=0.0,
                    data=X_sample[idx],
                    feature_names=feature_names,
                ),
                show=False,
                max_display=15,
            )
            plt.tight_layout()
            plt.savefig(output_dir / "waterfall_neg.png", dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"  Saved: waterfall_neg.png")
        except Exception as e:
            logger.warning(f"  Waterfall neg failed: {e}")

    logger.info(f"  All plots saved to {output_dir}")


def run_model_shap(model_name: str, X_train, X_test, y_train, output_root: Path, seed: int):
    """为单个模型运行 SHAP 分析。"""
    logger.info("\n" + "=" * 50)
    logger.info(f"Model: {model_name}")
    logger.info("=" * 50)

    # 预处理
    if model_name == "TabPFN_Physics":
        preprocessor = PreprocessingPipeline.for_model(model_name)
    else:
        preprocessor = StandardPreprocessor()

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    if isinstance(X_train_proc, pd.DataFrame):
        X_train_np = np.asarray(X_train_proc.values, dtype=np.float64)
        X_test_np = np.asarray(X_test_proc.values, dtype=np.float64)
        feature_names = list(X_train_proc.columns)
    else:
        X_train_np = np.asarray(X_train_proc, dtype=np.float64)
        X_test_np = np.asarray(X_test_proc, dtype=np.float64)
        feature_names = None

    logger.info(f"Features: {X_train_np.shape[1]}, shape: {X_train_np.shape}")

    # 训练模型
    model = create_model(model_name, device='cpu')
    logger.info("Training...")
    model.fit(X_train_np, y_train.values)
    logger.info("Training complete.")

    # SHAP 计算
    shap_result = compute_shap_fast(
        model, X_train_np, X_test_np, feature_names, seed=seed
    )
    shap_result["model"] = model

    # 绘图
    output_dir = output_root / model_name.lower().replace("_", "_")
    plot_shap(shap_result, output_dir, model_name)

    return shap_result


def main():
    global logger

    run_id = get_run_id("shap")
    output_root = PROJECT_ROOT / "results" / "shap"
    output_root.mkdir(parents=True, exist_ok=True)

    log_file = get_results_path("logs", f"{run_id}.log")
    logger = setup_logging("shap", log_file=log_file)
    logger.info(f"Run ID: {run_id}")
    logger.info(f"Start time: {datetime.now().isoformat()}")

    # 配置
    SAMPLE_SIZE = 1000
    SEED = 0

    # 加载数据
    logger.info("Loading raw data...")
    X, y = load_raw_data()

    set_global_seed(SEED)
    X_sample, y_sample = create_experiment_sample(X, y, n_samples=SAMPLE_SIZE, fault_rate=0.2, random_state=SEED)
    X_train, X_test, y_train, y_test = stratified_train_test_split(X_sample, y_sample, test_size=0.2, random_state=SEED)

    logger.info(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # TabPFN
    run_model_shap("TabPFN", X_train, X_test, y_train, output_root, SEED)

    # TabPFN_Physics
    run_model_shap("TabPFN_Physics", X_train, X_test, y_train, output_root, SEED)

    logger.info("\n" + "=" * 60)
    logger.info("SHAP analysis complete!")
    logger.info(f"Output: {output_root}")
    logger.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
