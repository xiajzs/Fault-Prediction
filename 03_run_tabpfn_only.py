#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
scripts/03_run_tabpfn_only.py
==============================
仅运行 TabPFN 模型实验（修复 bug 后）

修复了 scripts/02_run_benchmark.py 中 TabPFN 分支缺少 best_model 的 bug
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

# 添加项目根目录到路径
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
)
from src.preprocessing import PreprocessingPipeline
from src.models import (
    create_model,
    is_tabpfn_model,
)
from src.evaluation import compute_all_metrics

# 配置
SAMPLE_SIZES = [100, 200, 300, 500, 700, 1000]
N_SEEDS = 10
N_ITER_RANDOM_SEARCH = 30  # 非 TabPFN 模型的搜索次数

# TabPFN 专用配置
TABPFN_MODELS = ["TabPFN", "TabPFN_Physics"]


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
    训练并评估单个模型。

    Returns:
        包含指标和元信息的字典
    """
    set_global_seed(seed)

    # 获取预处理器类型
    prep_type = "tabpfn" if is_tabpfn_model(model_name) else "standard"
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

    # 创建并训练模型
    model = create_model(model_name)
    model.fit(X_train_processed, y_train.values)
    best_model = model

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


def run_tabpfn_benchmark(
    models: List[str],
    sample_sizes: List[int],
    n_seeds: int,
    output_dir: Path,
    run_id: str,
) -> pd.DataFrame:
    """
    运行 TabPFN 基准实验。

    仅针对 TabPFN 模型，跳过其他模型
    """
    logger = logging.getLogger("benchmark")

    # 加载数据
    logger.info("Loading raw data...")
    X, y = load_raw_data()
    logger.info(f"Raw data: {len(X):,} samples, fault rate: {y.mean():.4f}")

    all_records = []

    for size in sample_sizes:
        logger.info(f"\n========================================")
        logger.info(f"Sample size: {size}")
        logger.info(f"=======================================")

        for seed in range(n_seeds):
            for model_name in models:
                start_time = time.time()
                elapsed = time.time() - start_time

                # 进度: 计算当前是第几个
                total_done = len(all_records)
                total_runs = len(models) * len(sample_sizes) * n_seeds

                try:
                    # 创建实验样本（保持 20% 故障率）
                    X_sample, y_sample = create_experiment_sample(
                        X, y, n_samples=size, fault_rate=0.2, random_state=seed
                    )

                    # 划分训练/测试集（保持 20% 故障率）
                    X_train, X_test, y_train, y_test = stratified_train_test_split(
                        X_sample, y_sample, test_size=0.2, random_state=seed
                    )

                    # 训练和评估
                    record = train_and_evaluate(
                        X_train, y_train,
                        X_test, y_test,
                        model_name, seed, run_id,
                    )

                    elapsed = time.time() - start_time
                    eta = (elapsed / (total_done + 1)) * (total_runs - total_done - 1)

                    logger.info(
                        f"[{total_done + 1}/{total_runs}] "
                        f"Model: {model_name}, Size: {size}, Seed: {seed} | "
                        f"Elapsed: {format_duration(elapsed)}, ETA: {format_duration(eta)}"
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
    raw_output_path = output_dir / f"tabpfn_raw_{run_id}.csv"
    results_df.to_csv(raw_output_path, index=False)
    logger.info(f"\nRaw results saved to: {raw_output_path}")

    return results_df


def main():
    # 设置
    run_id = get_run_id("tabpfn")
    output_dir = get_results_path("metrics")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 日志
    log_file = get_results_path("logs", f"{run_id}.log")
    logger = setup_logging("tabpfn", log_file=log_file)
    logger.info(f"Run ID: {run_id}")
    logger.info(f"Start time: {datetime.now().isoformat()}")

    # 验证 TabPFN 模型
    for model_name in TABPFN_MODELS:
        try:
            create_model(model_name)
            logger.info(f"Model {model_name}: available")
        except Exception as e:
            logger.warning(f"Model {model_name}: not available ({e})")

    logger.info(f"\nModels to run: {TABPFN_MODELS}")

    # 确认运行
    total_runs = len(TABPFN_MODELS) * len(SAMPLE_SIZES) * N_SEEDS
    logger.info(f"Total runs: {total_runs}")
    logger.info(f"Estimated time: {format_duration(total_runs * 15)} (assuming 15s per run)")

    # 运行基准测试
    try:
        results_df = run_tabpfn_benchmark(
            models=TABPFN_MODELS,
            sample_sizes=SAMPLE_SIZES,
            n_seeds=N_SEEDS,
            output_dir=output_dir,
            run_id=run_id,
        )

        logger.info("\n" + "=" * 60)
        logger.info("TabPFN benchmark completed successfully!")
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