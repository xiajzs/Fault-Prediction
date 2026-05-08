#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
scripts/04_run_physics_ablation.py
===================================
重新运行 TabPFN_Physics 实验，验证物理特征是否生效。

对比:
- TabPFN (9 features, no physics)
- TabPFN_Physics (17 features, with 8 physics features)
"""

import sys
import time
from datetime import datetime
from pathlib import Path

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


def train_and_evaluate(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    seed: int,
    run_id: str,
) -> Dict[str, Any]:
    """训练并评估单个模型。"""
    from typing import Dict, Any
    set_global_seed(seed)

    preprocessor = PreprocessingPipeline.for_model(model_name)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    if isinstance(X_train_processed, pd.DataFrame):
        X_train_processed = X_train_processed.values
    if isinstance(X_test_processed, pd.DataFrame):
        X_test_processed = X_test_processed.values

    model = create_model(model_name)
    model.fit(X_train_processed, y_train.values)
    best_model = model

    y_pred = best_model.predict(X_test_processed)
    try:
        y_prob = best_model.predict_proba(X_test_processed)[:, 1]
    except Exception:
        y_prob = y_pred

    metrics = compute_all_metrics(y_test.values, y_pred, y_prob)
    return {
        "run_id": run_id,
        "model": model_name,
        "sample_size": len(X_train),
        "seed": seed,
        "n_features": X_train_processed.shape[1],
        **{k: v for k, v in metrics.to_dict().items()}
    }


def main():
    run_id = get_run_id("physics_test")
    output_dir = get_results_path("metrics")
    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = get_results_path("logs", f"{run_id}.log")
    logger = setup_logging("physics_test", log_file=log_file)
    logger.info(f"Run ID: {run_id}")
    logger.info(f"Start time: {datetime.now().isoformat()}")

    # 仅运行 TabPFN 和 TabPFN_Physics
    models = ["TabPFN", "TabPFN_Physics"]

    # 加载数据
    logger.info("Loading raw data...")
    X, y = load_raw_data()
    logger.info(f"Raw data: {len(X):,} samples, fault rate: {y.mean():.4f}")

    all_records = []
    total_runs = len(models) * len(SAMPLE_SIZES) * N_SEEDS

    for size in SAMPLE_SIZES:
        logger.info(f"\n=== Sample size: {size} ===")
        for seed in range(N_SEEDS):
            for model_name in models:
                try:
                    X_sample, y_sample = create_experiment_sample(
                        X, y, n_samples=size, fault_rate=0.2, random_state=seed
                    )
                    X_train, X_test, y_train, y_test = stratified_train_test_split(
                        X_sample, y_sample, test_size=0.2, random_state=seed
                    )

                    record = train_and_evaluate(
                        X_train, y_train,
                        X_test, y_test,
                        model_name, seed, run_id,
                    )
                    all_records.append(record)

                    done = len(all_records)
                    logger.info(f"[{done}/{total_runs}] {model_name} n={size} seed={seed} features={record['n_features']} F1={record['f1']:.4f}")

                except Exception as e:
                    logger.error(f"Error: {model_name} n={size} seed={seed}: {e}")
                    all_records.append({
                        "run_id": run_id,
                        "model": model_name,
                        "sample_size": size,
                        "seed": seed,
                        "error": str(e),
                    })

    results_df = pd.DataFrame(all_records)
    raw_output_path = output_dir / f"physics_ablation_{run_id}.csv"
    results_df.to_csv(raw_output_path, index=False)
    logger.info(f"\nResults saved to: {raw_output_path}")

    # 汇总对比
    logger.info("\n" + "=" * 60)
    logger.info("Physics Ablation Results")
    logger.info("=" * 60)

    for size in SAMPLE_SIZES:
        logger.info(f"\n--- n={size} ---")
        for model in models:
            subset = results_df[(results_df['model'] == model) & (results_df['sample_size'] == size)]
            if 'f1' in subset.columns:
                mean_f1 = subset['f1'].mean()
                std_f1 = subset['f1'].std()
                n_feat = subset['n_features'].iloc[0] if 'n_features' in subset.columns else '?'
                logger.info(f"  {model:16s}: F1={mean_f1:.4f}±{std_f1:.4f} (features={n_feat})")

    return 0


if __name__ == "__main__":
    sys.exit(main())