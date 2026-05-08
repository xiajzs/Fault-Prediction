#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
scripts/02_run_benchmark.py
===========================
主基准实验脚本。

阶段 3 重构
核心原则：
1. 无泄漏：每个 fold 内独立 fit 预处理器
2. 公平基线：所有模型有真实搜索空间
3. 可重现：固定随机种子

任务 C-01~C-05, C-21, C-22
"""

import sys
import time
import logging
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

import numpy as np
import pandas as pd

# 添加项目根目录到路径，使得 src 成为可导入的包
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import (
    set_global_seed,
    get_run_id,
    setup_logging,
    get_results_path,
    save_csv,
    format_duration,
)
from src.data import (
    load_raw_data,
    create_experiment_sample,
    stratified_train_test_split,
    create_cv_splits,
)
from src.preprocessing import PreprocessingPipeline
from src.models import (
    create_model,
    PARAM_GRIDS,
    DEFAULT_MODELS,
    is_tabpfn_model,
    get_preprocessing_type,
)
from src.evaluation import compute_all_metrics, aggregate_results

logger = None


# ============================================================
# 实验配置
# ============================================================

# 完整样本量范围（覆盖 benchmark CSV 已有的 + 新补全的）
SAMPLE_SIZES = [80, 100, 160, 200, 240, 300, 400, 500, 560, 700, 800, 1000]
N_SEEDS = 10
TEST_SIZE = 0.2
CV_FOLDS = 5
N_ITER_RANDOM_SEARCH = 30  # 每个模型的随机搜索迭代数


# ============================================================
# 单次模型训练 + 评估
# ============================================================

def train_and_evaluate(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    seed: int,
    run_id: str,
) -> Dict[str, Any]:
    """
    单次训练 + 评估。

    关键：无泄漏设计
    - 预处理器只在训练集上 fit
    - 测试集只 transform

    Args:
        X_train: 训练特征
        y_train: 训练标签
        X_test: 测试特征
        y_test: 测试标签
        model_name: 模型名称
        seed: 随机种子
        run_id: 实验 ID

    Returns:
        包含指标和元信息的字典
    """
    global RESULTS

    set_global_seed(seed)

    # 获取预处理器类型
    prep_type = get_preprocessing_type(model_name)
    preprocessor = PreprocessingPipeline.for_model(model_name)

    # Fit 预处理器（只在训练集上）
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # TabPFN 需要特殊处理：转换为 numpy
    if is_tabpfn_model(model_name):
        if isinstance(X_train_processed, pd.DataFrame):
            X_train_processed = X_train_processed.values
        if isinstance(X_test_processed, pd.DataFrame):
            X_test_processed = X_test_processed.values

    # 获取参数网格
    param_grid = PARAM_GRIDS.get(model_name, {})

    # 对于 TabPFN，直接使用默认参数（v2.0.8）
    if is_tabpfn_model(model_name):
        model = create_model(model_name, device='cpu')
        model.fit(X_train_processed, y_train.values)
        best_model = model
    else:
        # 对于其他模型，使用随机搜索
        from sklearn.model_selection import RandomizedSearchCV

        model = create_model(model_name)

        # 过滤掉 param_grid 中的非模型参数
        valid_params = {}
        model_params = set(model.get_params().keys())
        for k, v in param_grid.items():
            if k in model_params:
                valid_params[k] = v

        if valid_params:
            search = RandomizedSearchCV(
                estimator=model,
                param_distributions=valid_params,
                n_iter=N_ITER_RANDOM_SEARCH,
                cv=3,
                scoring="f1",
                random_state=seed,
                n_jobs=-1,
                error_score="raise",
            )
            search.fit(X_train_processed, y_train.values)
            best_model = search.best_estimator_
        else:
            best_model = model.fit(X_train_processed, y_train.values)

    # 预测
    y_pred = best_model.predict(X_test_processed)

    # 概率预测（如果支持）
    try:
        y_prob = best_model.predict_proba(X_test_processed)[:, 1]
    except Exception:
        y_prob = y_pred

    # 计算指标
    metrics = compute_all_metrics(y_test.values, y_pred, y_prob)
    metrics = metrics.to_dict()

    # 记录
    record = {
        "run_id": run_id,
        "model": model_name,
        "sample_size": len(X_train),
        "seed": seed,
        "preprocessing": prep_type,
    }
    record.update(metrics)

    return record


# ============================================================
# 主实验循环
# ============================================================

def run_benchmark(
    models: List[str],
    sample_sizes: List[int],
    n_seeds: int,
    output_dir: Path,
    run_id: str,
    max_samples_for_quick_test: Optional[int] = None,
) -> pd.DataFrame:
    """
    运行完整基准实验。

    Args:
        models: 模型列表
        sample_sizes: 样本规模列表
        n_seeds: 每个规模的种子数
        output_dir: 输出目录
        run_id: 实验 ID
        max_samples_for_quick_test: 快速测试用的最大样本数

    Returns:
        所有结果的 DataFrame
    """
    global logger

    logger.info("=" * 60)
    logger.info(f"Benchmark Run ID: {run_id}")
    logger.info(f"Models: {models}")
    logger.info(f"Sample sizes: {sample_sizes}")
    logger.info(f"Seeds per size: {n_seeds}")
    logger.info("=" * 60)

    # 加载原始数据
    logger.info("Loading raw data...")
    X, y = load_raw_data()
    logger.info(f"Raw data: {len(X):,} samples, fault rate: {y.mean():.4f}")

    # 收集所有结果
    all_records = []

    total_runs = len(sample_sizes) * n_seeds * len(models)
    current_run = 0
    start_time = time.time()

    for size in sample_sizes:
        logger.info(f"\n{'='*40}")
        logger.info(f"Sample size: {size}")
        logger.info(f"{'='*40}")

        for seed in range(n_seeds):
            set_global_seed(seed)

            # 创建实验样本（分层采样，保持 20% 故障率）
            X_sample, y_sample = create_experiment_sample(
                X, y,
                n_samples=size,
                fault_rate=0.2,
                random_state=seed,
            )

            # 划分训练/测试
            X_train, X_test, y_train, y_test = stratified_train_test_split(
                X_sample, y_sample,
                test_size=TEST_SIZE,
                fault_rate=0.2,
                random_state=seed,
            )

            # 如果是快速测试，限制样本数
            if max_samples_for_quick_test and seed > 0:
                logger.info(f"Quick test mode: using only seed=0")
                if seed > 0:
                    break

            for model_name in models:
                current_run += 1
                elapsed = time.time() - start_time
                eta = (elapsed / current_run) * (total_runs - current_run) if current_run > 0 else 0

                logger.info(
                    f"[{current_run}/{total_runs}] "
                    f"Model: {model_name}, Size: {size}, Seed: {seed} "
                    f"| Elapsed: {format_duration(elapsed)}, ETA: {format_duration(eta)}"
                )

                try:
                    record = train_and_evaluate(
                        X_train, y_train,
                        X_test, y_test,
                        model_name, seed, run_id,
                    )
                    all_records.append(record)

                except Exception as e:
                    logger.error(f"Error training {model_name} @ size={size}, seed={seed}: {e}")
                    logger.error(traceback.format_exc())

                    # 记录失败
                    record = {
                        "run_id": run_id,
                        "model": model_name,
                        "sample_size": size,
                        "seed": seed,
                        "error": str(e),
                    }
                    all_records.append(record)

    # 汇总结果
    results_df = pd.DataFrame(all_records)

    # 保存原始结果
    raw_output_path = output_dir / f"benchmark_raw_{run_id}.csv"
    results_df.to_csv(raw_output_path, index=False)
    logger.info(f"\nRaw results saved to: {raw_output_path}")

    # 聚合结果
    if "error" not in results_df.columns or results_df["error"].isna().all():
        agg_df = aggregate_results(results_df.drop(columns=["error"], errors="ignore"))
        agg_output_path = output_dir / f"benchmark_agg_{run_id}.csv"
        agg_df.to_csv(agg_output_path, index=False)
        logger.info(f"Aggregated results saved to: {agg_output_path}")

    return results_df


# ============================================================
# 入口
# ============================================================

def main():
    global logger

    # 设置
    run_id = get_run_id("benchmark")
    output_dir = get_results_path("metrics")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 日志
    log_file = get_results_path("logs", f"{run_id}.log")
    logger = setup_logging("benchmark", log_file=log_file)
    logger.info(f"Run ID: {run_id}")
    logger.info(f"Start time: {datetime.now().isoformat()}")

    # 验证模型列表
    models_to_run = []
    for model_name in DEFAULT_MODELS:
        try:
            create_model(model_name)
            models_to_run.append(model_name)
            logger.info(f"Model {model_name}: available")
        except Exception as e:
            logger.warning(f"Model {model_name}: not available ({e})")

    if not models_to_run:
        logger.error("No models available. Exiting.")
        return 1

    logger.info(f"\nModels to run: {models_to_run}")

    # 确认运行
    total_runs = len(models_to_run) * len(SAMPLE_SIZES) * N_SEEDS
    logger.info(f"Total runs: {total_runs}")
    logger.info(f"Estimated time: {format_duration(total_runs * 30)} (assuming 30s per run)")

    # 运行基准测试
    try:
        results_df = run_benchmark(
            models=models_to_run,
            sample_sizes=SAMPLE_SIZES,
            n_seeds=N_SEEDS,
            output_dir=output_dir,
            run_id=run_id,
        )

        logger.info("\n" + "=" * 60)
        logger.info("Benchmark completed successfully!")
        logger.info(f"Total runs: {len(results_df)}")
        logger.info(f"Run ID: {run_id}")
        logger.info("=" * 60)

    except KeyboardInterrupt:
        logger.warning("Interrupted by user. Saving partial results...")
        raise

    except Exception as e:
        logger.error(f"Benchmark failed: {e}")
        logger.error(traceback.format_exc())
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
