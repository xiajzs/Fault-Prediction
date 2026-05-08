#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
scripts/06_run_conformal.py
============================
共形预测实验（创新 C）。

使用 Class-Conditional Conformal Prediction (CCCP) 提供部署级
不确定性量化，带有限样本覆盖率保证。

运行：
    python scripts/06_run_conformal.py
"""

import sys
import time
import logging
from datetime import datetime
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import set_global_seed, get_run_id, setup_logging, get_results_path, format_duration
from src.data import load_raw_data, create_experiment_sample, stratified_train_test_split
from src.preprocessing import PreprocessingPipeline
from src.models import create_model, get_preprocessing_type
from src.conformal import run_conformal_experiment

logger = None

# 实验配置
SAMPLE_SIZE = 1000  # 保证 calibration set 充足（30% = 300条）
N_SEEDS = 5
ALPHAS = [0.05, 0.10, 0.20]
CALIBRATION_RATIO = 0.3
TEST_SIZE = 0.2

# 参与共形预测的模型（需要 predict_proba）
MODELS = ["TabPFN", "CatBoost", "LightGBM", "RandomForest"]


def main():
    global logger

    run_id = get_run_id("conformal")
    output_dir = get_results_path("metrics")
    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = get_results_path("logs", f"{run_id}.log")
    logger = setup_logging("conformal", log_file=log_file)
    logger.info(f"Run ID: {run_id}")
    logger.info(f"Start time: {datetime.now().isoformat()}")

    # 加载数据
    logger.info("Loading raw data...")
    X, y = load_raw_data()
    logger.info(f"Raw data: {len(X):,} samples")

    all_records = []
    total_runs = len(MODELS) * N_SEEDS * len(ALPHAS)
    current_run = 0
    start_time = time.time()

    for model_name in MODELS:
        logger.info(f"\n{'='*50}")
        logger.info(f"Model: {model_name}")
        logger.info(f"{'='*50}")

        for seed in range(N_SEEDS):
            set_global_seed(seed)

            # 创建实验样本
            X_sample, y_sample = create_experiment_sample(
                X, y, n_samples=SAMPLE_SIZE, fault_rate=0.2, random_state=seed
            )
            X_train, X_test, y_train, y_test = stratified_train_test_split(
                X_sample, y_sample, test_size=TEST_SIZE, random_state=seed
            )

            # 预处理
            prep_type = get_preprocessing_type(model_name)
            preprocessor = PreprocessingPipeline.for_model(model_name)
            X_train_proc = preprocessor.fit_transform(X_train)
            X_test_proc = preprocessor.transform(X_test)

            if "tabpfn" in model_name.lower():
                if isinstance(X_train_proc, pd.DataFrame):
                    X_train_proc = X_train_proc.values
                if isinstance(X_test_proc, pd.DataFrame):
                    X_test_proc = X_test_proc.values

            X_tr_np = X_train_proc.values if hasattr(X_train_proc, 'values') else X_train_proc
            X_te_np = X_test_proc.values if hasattr(X_test_proc, 'values') else X_test_proc

            # 创建模型实例（未训练）
            model = create_model(model_name, device='cpu')

            for alpha in ALPHAS:
                current_run += 1
                elapsed = time.time() - start_time
                eta = (elapsed / current_run) * (total_runs - current_run) if current_run > 0 else 0

                logger.info(
                    f"[{current_run}/{total_runs}] "
                    f"{model_name} seed={seed} alpha={alpha} "
                    f"| ETA: {format_duration(eta)}"
                )

                try:
                    # 运行 CCCP
                    records = run_conformal_experiment(
                        model=model,
                        X_train=X_tr_np,
                        y_train=y_train.values,
                        X_test=X_te_np,
                        y_test=y_test.values,
                        alphas=[alpha],
                        n_seeds=1,
                        calibration_ratio=CALIBRATION_RATIO,
                    )

                    for rec in records:
                        rec["model"] = model_name
                        rec["preprocessing"] = prep_type
                        rec["sample_size"] = SAMPLE_SIZE
                        rec["run_id"] = run_id
                        all_records.append(rec)

                except Exception as e:
                    import traceback
                    logger.error(f"Error: {model_name} seed={seed} alpha={alpha}: {e}")
                    logger.error(traceback.format_exc())
                    all_records.append({
                        "run_id": run_id,
                        "model": model_name,
                        "seed": seed,
                        "alpha": alpha,
                        "error": str(e),
                    })

    # 保存结果
    results_df = pd.DataFrame(all_records)
    output_path = output_dir / f"conformal_{run_id}.csv"
    results_df.to_csv(output_path, index=False)
    logger.info(f"\nResults saved to: {output_path}")

    # 汇总
    logger.info("\n" + "=" * 60)
    logger.info("Conformal Prediction Results Summary")
    logger.info("=" * 60)

    if "error" not in results_df.columns:
        for model_name in MODELS:
            for alpha in ALPHAS:
                subset = results_df[(results_df['model'] == model_name) & (results_df['alpha'] == alpha)]
                if len(subset) > 0 and 'coverage' in subset.columns:
                    mean_cov = subset['coverage'].mean()
                    mean_rr = subset['reject_rate'].mean()
                    mean_sa = subset['selective_accuracy'].mean()
                    mean_sz = subset['avg_set_size'].mean()
                    logger.info(
                        f"  {model_name:16s} alpha={alpha}: "
                        f"coverage={mean_cov:.4f}, reject_rate={mean_rr:.4f}, "
                        f"selective_acc={mean_sa:.4f}, avg_set_size={mean_sz:.4f}"
                    )

    logger.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
