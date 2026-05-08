#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
scripts/02b_run_tabpfn_complete.py
===================================
补全 TabPFN 和 TabPFN_Physics 在所有样本量下的基准数据。

Phase 0 修复：TabPFN 2.0.8 已修复，此脚本补全之前崩溃的样本量。
TabPFN 不需要 RandomizedSearchCV，只需 fit + predict，速度快。
"""

import sys
import time
import logging
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import (
    set_global_seed,
    get_run_id,
    setup_logging,
    get_results_path,
    format_duration,
)
from src.data import (
    load_raw_data,
    create_experiment_sample,
    stratified_train_test_split,
)
from src.preprocessing import PreprocessingPipeline
from src.models import create_model, is_tabpfn_model, get_preprocessing_type
from src.evaluation import compute_all_metrics

logger = None

# 完整样本量范围
SAMPLE_SIZES = [80, 100, 160, 200, 240, 300, 400, 500, 560, 700, 800, 1000]
N_SEEDS = 10
TEST_SIZE = 0.2


def train_and_evaluate(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    seed: int,
    run_id: str,
) -> Dict[str, Any]:
    """训练并评估 TabPFN 模型（无 RandomizedSearchCV）。"""
    set_global_seed(seed)

    prep_type = get_preprocessing_type(model_name)
    preprocessor = PreprocessingPipeline.for_model(model_name)

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    if is_tabpfn_model(model_name):
        if isinstance(X_train_processed, pd.DataFrame):
            X_train_processed = X_train_processed.values
        if isinstance(X_test_processed, pd.DataFrame):
            X_test_processed = X_test_processed.values

    model = create_model(model_name, device='cpu')
    model.fit(X_train_processed, y_train.values)

    y_pred = model.predict(X_test_processed)
    try:
        y_prob = model.predict_proba(X_test_processed)[:, 1]
    except Exception:
        y_prob = y_pred

    metrics = compute_all_metrics(y_test.values, y_pred, y_prob)
    metrics = metrics.to_dict()
    metrics['n_features'] = X_train_processed.shape[1]

    record = {
        "run_id": run_id,
        "model": model_name,
        "sample_size": len(X_train),
        "seed": seed,
        "preprocessing": prep_type,
    }
    record.update(metrics)
    return record


def main():
    global logger

    run_id = get_run_id("tabpfn_complete")
    output_dir = get_results_path("metrics")
    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = get_results_path("logs", f"{run_id}.log")
    logger = setup_logging("tabpfn_complete", log_file=log_file)
    logger.info(f"Run ID: {run_id}")
    logger.info(f"Start time: {datetime.now().isoformat()}")

    models = ["TabPFN", "TabPFN_Physics"]
    logger.info(f"Models: {models}")
    logger.info(f"Sample sizes: {SAMPLE_SIZES}")
    logger.info(f"Seeds per size: {N_SEEDS}")

    X, y = load_raw_data()
    logger.info(f"Raw data: {len(X):,} samples, fault rate: {y.mean():.4f}")

    all_records = []
    total_runs = len(models) * len(SAMPLE_SIZES) * N_SEEDS
    current_run = 0
    start_time = time.time()

    for size in SAMPLE_SIZES:
        logger.info(f"\n=== Sample size: {size} ===")
        for seed in range(N_SEEDS):
            set_global_seed(seed)

            X_sample, y_sample = create_experiment_sample(
                X, y, n_samples=size, fault_rate=0.2, random_state=seed
            )
            X_train, X_test, y_train, y_test = stratified_train_test_split(
                X_sample, y_sample, test_size=TEST_SIZE, random_state=seed
            )

            for model_name in models:
                current_run += 1
                elapsed = time.time() - start_time
                eta = (elapsed / current_run) * (total_runs - current_run) if current_run > 0 else 0

                logger.info(
                    f"[{current_run}/{total_runs}] "
                    f"{model_name} n={size} seed={seed} "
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
                    logger.error(f"Error: {model_name} n={size} seed={seed}: {e}")
                    logger.error(traceback.format_exc())
                    all_records.append({
                        "run_id": run_id,
                        "model": model_name,
                        "sample_size": size,
                        "seed": seed,
                        "error": str(e),
                    })

    results_df = pd.DataFrame(all_records)
    raw_output_path = output_dir / f"tabpfn_complete_{run_id}.csv"
    results_df.to_csv(raw_output_path, index=False)
    logger.info(f"\nRaw results saved to: {raw_output_path}")

    # 聚合
    valid = results_df.drop(columns=["error"], errors="ignore")
    valid = valid[~valid["f1"].isna()] if "f1" in valid.columns else valid
    if "f1" in valid.columns:
        from src.evaluation import aggregate_results
        agg_df = aggregate_results(valid.drop(columns=["error"], errors="ignore"))
        agg_output_path = output_dir / f"tabpfn_complete_agg_{run_id}.csv"
        agg_df.to_csv(agg_output_path, index=False)
        logger.info(f"Aggregated results saved to: {agg_output_path}")

    logger.info("\n" + "=" * 60)
    logger.info("TabPFN complete benchmark finished!")
    logger.info(f"Total runs: {len(results_df)}")
    logger.info(f"Errors: {results_df['error'].notna().sum() if 'error' in results_df.columns else 0}")
    logger.info("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
