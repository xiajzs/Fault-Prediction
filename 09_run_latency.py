#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
scripts/09_run_latency.py
===========================
推理速度测试（修正 TabPFN 声明）。

旧论文声称 "TabPFN 0.63ms" 实际是逐条调用（最慢模式）。
本脚本测试批量推理的真实速度。

运行：
    python scripts/09_run_latency.py
"""

import sys
import time
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import set_global_seed, get_run_id, setup_logging, get_results_path
from src.data import load_raw_data, create_experiment_sample, stratified_train_test_split
from src.preprocessing import PreprocessingPipeline
from src.models import create_model, get_preprocessing_type, is_tabpfn_model

logger = None

MODELS = ["TabPFN", "CatBoost", "LightGBM", "RandomForest", "XGBoost"]
BATCH_SIZES = [1, 10, 50, 100]  # 移除 500（TabPFN 太慢）
N_REPEAT = 30  # 重复次数（TabPFN 敏感）
N_WARMUP = 5   # 预热次数
TEST_SAMPLE_SIZE = 1000  # 用于训练模型的样本量


def benchmark_predict(model, X: np.ndarray, n_repeat: int = 100) -> Dict:
    """
    测量模型预测时间。

    Args:
        model: 已训练的模型
        X: 批量预测数据
        n_repeat: 重复次数

    Returns:
        时间统计字典
    """
    # 预热
    for _ in range(N_WARMUP):
        _ = model.predict(X[:min(50, len(X))])

    # 计时
    times = []
    for _ in range(n_repeat):
        t0 = time.perf_counter()
        _ = model.predict(X)
        t1 = time.perf_counter()
        times.append(t1 - t0)

    times = np.array(times) * 1000  # 转换为 ms

    return {
        "mean_ms": times.mean(),
        "median_ms": np.median(times),
        "std_ms": times.std(),
        "p95_ms": np.percentile(times, 95),
        "p99_ms": np.percentile(times, 99),
        "min_ms": times.min(),
        "max_ms": times.max(),
    }


def benchmark_fit(model, X: np.ndarray, y: np.ndarray, n_repeat: int = 3) -> Dict:
    """测量模型训练时间。"""
    times = []
    for _ in range(n_repeat):
        from sklearn.base import clone
        m = clone(model)
        t0 = time.perf_counter()
        m.fit(X, y)
        t1 = time.perf_counter()
        times.append(t1 - t0)

    times = np.array(times) * 1000  # ms

    return {
        "fit_mean_ms": times.mean(),
        "fit_std_ms": times.std(),
    }


def get_model_memory_mb(model) -> float:
    """估算模型内存占用（MB）。"""
    import pickle
    try:
        model_bytes = pickle.dumps(model)
        return len(model_bytes) / (1024 * 1024)
    except Exception:
        return 0.0


def main():
    global logger

    run_id = get_run_id("latency")
    output_dir = get_results_path("metrics")
    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = get_results_path("logs", f"{run_id}.log")
    logger = setup_logging("latency", log_file=log_file)
    logger.info(f"Run ID: {run_id}")
    logger.info(f"Start time: {datetime.now().isoformat()}")

    # 加载数据
    logger.info("Loading raw data...")
    X, y = load_raw_data()

    set_global_seed(42)
    X_sample, y_sample = create_experiment_sample(X, y, n_samples=TEST_SAMPLE_SIZE, fault_rate=0.2, random_state=42)
    X_train, X_test, y_train, y_test = stratified_train_test_split(X_sample, y_sample, test_size=0.2, random_state=42)

    all_records = []

    for model_name in MODELS:
        logger.info(f"\n{'='*50}")
        logger.info(f"Benchmarking: {model_name}")
        logger.info(f"{'='*50}")

        prep_type = get_preprocessing_type(model_name)
        preprocessor = PreprocessingPipeline.for_model(model_name)
        X_train_proc = preprocessor.fit_transform(X_train)
        X_test_proc = preprocessor.transform(X_test)

        if is_tabpfn_model(model_name):
            if isinstance(X_train_proc, pd.DataFrame):
                X_train_proc = X_train_proc.values
            if isinstance(X_test_proc, pd.DataFrame):
                X_test_proc = X_test_proc.values

        X_train_np = X_train_proc
        X_test_np = X_test_proc

        # 训练
        logger.info(f"  Training on {len(X_train_np)} samples...")
        model = create_model(model_name, device='cpu')

        t_fit_start = time.perf_counter()
        model.fit(X_train_np, y_train.values)
        t_fit = (time.perf_counter() - t_fit_start) * 1000
        logger.info(f"  Fit time: {t_fit:.1f} ms")

        # 训练时间测量（3次取平均，但 TabPFN 只测1次因为预训练）
        n_fit_repeat = 1 if is_tabpfn_model(model_name) else 3
        fit_times = []
        for _ in range(n_fit_repeat - 1):
            from sklearn.base import clone
            m = clone(model)
            t0 = time.perf_counter()
            m.fit(X_train_np, y_train.values)
            fit_times.append((time.perf_counter() - t0) * 1000)
        if fit_times:
            t_fit = np.mean(fit_times)
            logger.info(f"  Avg fit time ({n_fit_repeat} runs): {t_fit:.1f} ms")

        # 内存
        mem_mb = get_model_memory_mb(model)
        logger.info(f"  Model size: {mem_mb:.2f} MB")

        # 不同批量大小的推理速度
        n_repeat = 10 if is_tabpfn_model(model_name) else 30
        for batch_size in BATCH_SIZES:
            if batch_size > len(X_test_np):
                continue
            # TabPFN 在大 batch 时极慢，跳过大 batch
            if is_tabpfn_model(model_name) and batch_size > 100:
                logger.info(f"  batch={batch_size:4d}: skipped (TabPFN too slow on CPU)")
                continue

            X_batch = X_test_np[:batch_size]
            timings = benchmark_predict(model, X_batch, n_repeat)

            logger.info(
                f"  batch={batch_size:4d}: "
                f"mean={timings['mean_ms']:.2f}ms, "
                f"median={timings['median_ms']:.2f}ms, "
                f"p95={timings['p95_ms']:.2f}ms"
            )

            record = {
                "run_id": run_id,
                "model": model_name,
                "preprocessing": prep_type,
                "batch_size": batch_size,
                "n_train": len(X_train_np),
                "fit_time_ms": t_fit,
                "model_size_mb": mem_mb,
                "predict_mean_ms": timings['mean_ms'],
                "predict_median_ms": timings['median_ms'],
                "predict_std_ms": timings['std_ms'],
                "predict_p95_ms": timings['p95_ms'],
                "predict_p99_ms": timings['p99_ms'],
                "predict_min_ms": timings['min_ms'],
                "predict_max_ms": timings['max_ms'],
            }
            all_records.append(record)

        # 单样本推理速度（TabPFN 最慢模式的真实测量）
        if len(X_test_np) > 0:
            X_single = X_test_np[:1]
            n_single = 10 if is_tabpfn_model(model_name) else 30
            single_times = []
            for _ in range(n_single):
                t0 = time.perf_counter()
                _ = model.predict(X_single)
                t1 = time.perf_counter()
                single_times.append((t1 - t0) * 1000)

            single_times = np.array(single_times)
            logger.info(
                f"  SINGLE INSTANCE: mean={single_times.mean():.2f}ms, "
                f"p95={np.percentile(single_times, 95):.2f}ms"
            )

            # 记录到 batch_size=1 的记录中
            for rec in all_records:
                if rec["model"] == model_name and rec["batch_size"] == 1:
                    rec["single_instance_mean_ms"] = single_times.mean()
                    rec["single_instance_p95_ms"] = np.percentile(single_times, 95)

    # 保存结果
    results_df = pd.DataFrame(all_records)
    output_path = output_dir / f"latency_{run_id}.csv"
    results_df.to_csv(output_path, index=False)
    logger.info(f"\nResults saved to: {output_path}")

    # Excel 输出
    excel_path = output_dir / f"model_inference_speed.xlsx"
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        results_df.to_excel(writer, sheet_name='latency', index=False)

        # 汇总表：各模型在 batch=100 和 batch=500 时的速度
        summary = results_df[results_df['batch_size'].isin([100, 500])][
            ['model', 'batch_size', 'predict_mean_ms', 'predict_median_ms', 'predict_p95_ms', 'fit_time_ms', 'model_size_mb']
        ].sort_values(['batch_size', 'predict_mean_ms'])
        summary.to_excel(writer, sheet_name='summary', index=False)

    logger.info(f"Excel saved to: {excel_path}")

    # 打印总结
    logger.info("\n" + "=" * 60)
    logger.info("Latency Summary (batch=500)")
    logger.info("=" * 60)
    batch_500 = results_df[results_df['batch_size'] == 500]
    for _, row in batch_500.sort_values('predict_mean_ms').iterrows():
        logger.info(
            f"  {row['model']:16s}: "
            f"mean={row['predict_mean_ms']:.2f}ms, "
            f"median={row['predict_median_ms']:.2f}ms, "
            f"p95={row['predict_p95_ms']:.2f}ms, "
            f"fit={row['fit_time_ms']:.0f}ms, "
            f"size={row['model_size_mb']:.1f}MB"
        )

    logger.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
