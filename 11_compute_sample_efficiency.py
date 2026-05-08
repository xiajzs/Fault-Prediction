#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
scripts/11_compute_sample_efficiency.py
========================================
样本效率前沿分析（N* 表格）。

从已完成的 benchmark CSV 提取数据，计算每个模型达到
目标 F1 阈值所需的最小样本数 N*。

目标 F1: 0.80, 0.85, 0.90, 0.95

运行：
    python scripts/11_compute_sample_efficiency.py
"""

import sys
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import get_run_id, setup_logging, get_results_path

logger = None

TARGET_F1_LEVELS = [0.80, 0.85, 0.90, 0.95]


def interpolate_n_star(
    sizes: np.ndarray,
    f1_means: np.ndarray,
    f1_stds: np.ndarray,
    target_f1: float,
) -> dict:
    """
    插值计算达到目标 F1 所需的最少样本数 N*。

    Args:
        sizes: 样本量数组（已排序）
        f1_means: 对应的 F1 均值
        f1_stds: 对应的 F1 标准差
        target_f1: 目标 F1

    Returns:
        包含 N* 和相关信息的字典
    """
    result = {
        "target_f1": target_f1,
        "n_star": None,
        "n_star_std": None,
        "interpolated": False,
        "note": "",
    }

    # 找到所有超过目标的样本量
    above_target = f1_means >= target_f1

    if not above_target.any():
        # 从未达到目标
        max_f1 = f1_means.max()
        result["note"] = f"Max F1={max_f1:.4f} < {target_f1:.2f}"
        return result

    # 找到第一个达到目标的样本量
    first_idx = np.argmax(above_target)

    if first_idx == 0:
        # 最小样本量就达到目标
        result["n_star"] = int(sizes[0])
        result["n_star_std"] = float(f1_stds[0])
        result["note"] = "Achieved at minimum sample size"
        return result

    # 线性插值找到精确的 N*
    s0, s1 = sizes[first_idx - 1], sizes[first_idx]
    f0, f1 = f1_means[first_idx - 1], f1_means[first_idx]

    if f1 == f0:
        result["n_star"] = int(s1)
        result["n_star_std"] = float(f1_stds[first_idx])
        result["interpolated"] = False
        result["note"] = "No interpolation needed"
        return result

    # 线性插值: n* = s0 + (target - f0) * (s1 - s0) / (f1 - f0)
    n_star = s0 + (target_f1 - f0) * (s1 - s0) / (f1 - f0)
    n_star = max(s0, min(s1, n_star))  # 限制在 [s0, s1]

    # 估算 N* 的不确定性：基于两个端点的 std 传播
    std_at_n_star = f1_stds[first_idx - 1] + (f1_stds[first_idx] - f1_stds[first_idx - 1]) * (n_star - s0) / (s1 - s0)

    result["n_star"] = int(np.round(n_star))
    result["n_star_std"] = float(std_at_n_star)
    result["interpolated"] = True
    result["note"] = f"Interpolated between n={s0} (F1={f0:.4f}) and n={s1} (F1={f1:.4f})"
    return result


def compute_sample_efficiency(
    df: pd.DataFrame,
    target_f1_levels: list,
) -> pd.DataFrame:
    """
    计算所有模型的样本效率前沿。

    Args:
        df: benchmark 结果 DataFrame
        target_f1_levels: 目标 F1 列表

    Returns:
        N* 表格 DataFrame
    """
    results = []
    models = sorted(df['model'].unique())

    for model_name in models:
        model_df = df[df['model'] == model_name]

        row = {"model": model_name}

        for target in target_f1_levels:
            size_groups = model_df.groupby('sample_size')['f1'].agg(['mean', 'std']).reset_index()
            size_groups = size_groups.sort_values('sample_size')

            if len(size_groups) < 2:
                row[f"n_star_f1{target}"] = None
                row[f"n_star_f1{target}_std"] = None
                row[f"note_f1{target}"] = "Insufficient data"
                continue

            n_star_result = interpolate_n_star(
                size_groups['sample_size'].values,
                size_groups['mean'].values,
                size_groups['std'].values,
                target,
            )

            row[f"n_star_f1{target}"] = n_star_result["n_star"]
            row[f"n_star_f1{target}_std"] = n_star_result.get("n_star_std")
            row[f"note_f1{target}"] = n_star_result["note"]

        results.append(row)

    return pd.DataFrame(results)


def main():
    global logger

    run_id = get_run_id("sample_efficiency")
    output_dir = get_results_path("tables")
    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = get_results_path("logs", f"{run_id}.log")
    logger = setup_logging("sample_efficiency", log_file=log_file)
    logger.info(f"Run ID: {run_id}")
    logger.info(f"Start time: {datetime.now().isoformat()}")

    # 尝试加载补全后的 TabPFN benchmark
    metrics_dir = get_results_path("metrics")

    csv_files = list(metrics_dir.glob("tabpfn_complete_*.csv"))
    if csv_files:
        tabpfn_df = pd.read_csv(csv_files[-1])
        logger.info(f"Loaded TabPFN complete benchmark: {len(tabpfn_df)} rows")
    else:
        tabpfn_df = pd.DataFrame()
        logger.warning("No tabpfn_complete CSV found, will use existing data")

    # 加载传统模型 benchmark
    bench_csv = metrics_dir / "benchmark_raw_benchmark_20260425_235500_6719ae.csv"
    if bench_csv.exists():
        bench_df = pd.read_csv(bench_csv)
        # 只取非 TabPFN 模型
        bench_df = bench_df[~bench_df['model'].isin(['TabPFN', 'TabPFN_Physics'])]
        bench_df = bench_df[bench_df['f1'].notna()]
        logger.info(f"Loaded baseline benchmark: {len(bench_df)} rows (non-TabPFN)")
    else:
        bench_df = pd.DataFrame()
        logger.warning("No baseline benchmark CSV found")

    # 加载 TabPFN physics ablation（包含 TabPFN 和 TabPFN_Physics）
    physics_csv = metrics_dir / "physics_ablation_physics_test_20260426_013523_e38f23.csv"
    if physics_csv.exists():
        physics_df = pd.read_csv(physics_csv)
        physics_df = physics_df[physics_df['f1'].notna()]
        logger.info(f"Loaded physics ablation: {len(physics_df)} rows")
    else:
        physics_df = pd.DataFrame()

    # 合并 TabPFN 数据：优先用补全的，补全的没有则用 physics ablation
    tabpfn_combined = pd.DataFrame()
    if len(tabpfn_df) > 0:
        tabpfn_combined = tabpfn_df[tabpfn_df['f1'].notna()][['model', 'sample_size', 'seed', 'f1']].copy()

    if len(physics_df) > 0:
        physics_tabpfn = physics_df[physics_df['model'] == 'TabPFN'][['model', 'sample_size', 'seed', 'f1']].copy()
        if len(tabpfn_combined) > 0:
            # 合并，优先用补全的数据
            existing = set(zip(tabpfn_combined['model'], tabpfn_combined['sample_size'], tabpfn_combined['seed']))
            new_rows = physics_tabpfn[
                ~physics_tabpfn.apply(lambda r: (r['model'], r['sample_size'], r['seed']) in existing, axis=1)
            ]
            tabpfn_combined = pd.concat([tabpfn_combined, new_rows], ignore_index=True)
        else:
            tabpfn_combined = physics_tabpfn

    # TabPFN_Physics
    if len(physics_df) > 0:
        physics_ph = physics_df[physics_df['model'] == 'TabPFN_Physics'][['model', 'sample_size', 'seed', 'f1']].copy()
        if len(tabpfn_combined) > 0:
            existing = set(zip(tabpfn_combined['model'], tabpfn_combined['sample_size'], tabpfn_combined['seed']))
            new_rows = physics_ph[
                ~physics_ph.apply(lambda r: (r['model'], r['sample_size'], r['seed']) in existing, axis=1)
            ]
            tabpfn_combined = pd.concat([tabpfn_combined, new_rows], ignore_index=True)
        else:
            tabpfn_combined = physics_ph

    # 合并所有数据
    all_data = pd.concat([
        bench_df[['model', 'sample_size', 'seed', 'f1']] if 'f1' in bench_df.columns else bench_df,
        tabpfn_combined,
    ], ignore_index=True)

    all_data = all_data[all_data['f1'].notna()]
    logger.info(f"Combined data: {len(all_data)} rows")

    # 过滤有效的模型
    valid_models = []
    for model_name in all_data['model'].unique():
        model_df = all_data[all_data['model'] == model_name]
        sizes = sorted(model_df['sample_size'].unique())
        if len(sizes) >= 2:
            valid_models.append(model_name)

    all_data = all_data[all_data['model'].isin(valid_models)]
    logger.info(f"Valid models: {valid_models}")

    # 计算样本效率前沿
    n_star_df = compute_sample_efficiency(all_data, TARGET_F1_LEVELS)

    # 计算相对 CatBoost 的样本效率
    catboost_row = n_star_df[n_star_df['model'] == 'CatBoost']
    if len(catboost_row) > 0:
        for target in TARGET_F1_LEVELS:
            n_star_col = f"n_star_f1{target}"
            if n_star_col in n_star_df.columns and catboost_row[n_star_col].values[0] is not None:
                catboost_n = catboost_row[n_star_col].values[0]
                for idx, row in n_star_df.iterrows():
                    if row[n_star_col] is not None and catboost_n > 0:
                        ratio = catboost_n / row[n_star_col]
                        n_star_df.at[idx, f"efficiency_vs_catboost_f1{target}"] = round(ratio, 2)

    # 保存
    csv_path = output_dir / f"sample_efficiency_frontier_{run_id}.csv"
    n_star_df.to_csv(csv_path, index=False)
    logger.info(f"\nN* table saved to: {csv_path}")

    # 打印表格
    logger.info("\n" + "=" * 80)
    logger.info("Sample Efficiency Frontier (N* table)")
    logger.info("=" * 80)
    display_cols = ['model'] + [f"n_star_f1{t}" for t in TARGET_F1_LEVELS]
    display_df = n_star_df[display_cols].copy()
    display_df.columns = ['Model', 'N*@F1=0.80', 'N*@F1=0.85', 'N*@F1=0.90', 'N*@F1=0.95']
    logger.info(f"\n{display_df.to_string(index=False)}")

    # 保存为 Excel
    excel_path = output_dir / "sample_efficiency_frontier.xlsx"
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        display_df.to_excel(writer, sheet_name='N_star_table', index=False)
        n_star_df.to_excel(writer, sheet_name='full_results', index=False)

        # 详细 F1 曲线数据
        detail = all_data.groupby(['model', 'sample_size'])['f1'].agg(['mean', 'std', 'count']).reset_index()
        detail.columns = ['Model', 'Sample Size', 'F1 Mean', 'F1 Std', 'N Seeds']
        detail.to_excel(writer, sheet_name='detailed_F1', index=False)

    logger.info(f"Excel saved to: {excel_path}")
    logger.info("=" * 80)

    return 0


if __name__ == "__main__":
    sys.exit(main())
