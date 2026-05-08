#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
scripts/00_data_audit.py
=======================
数据真实性审计脚本

任务 C-22（修改建议.md §5.2）
输出：
    results/audit/data_audit_report.md
    results/audit/data_dictionary.csv
    results/audit/class_distribution.csv
    results/audit/missingness_report.csv
    results/audit/outlier_screening.csv

注意：
    - 不做 train/test split
    - 不 fit 任何 preprocessor
    - 只做描述性统计
"""

import pandas as pd
import numpy as np
from pathlib import Path
import datetime

# ============================
# 路径配置
# ============================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "train_data.csv"
DATA_TEST = PROJECT_ROOT / "data" / "test_data.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("数据真实性审计 / Data Audit")
print(f"时间: {datetime.datetime.now().isoformat()}")
print("=" * 60)

# ============================
# 1. 读取数据
# ============================
print("\n[1/6] 读取数据...")
df = pd.read_csv(DATA_RAW)
print(f"    原始数据形状: {df.shape}")
print(f"    样本量: {len(df):,}")
print(f"    列数: {len(df.columns)}")
print(f"    列名: {list(df.columns)}")

# ============================
# 2. 基本信息
# ============================
print("\n[2/6] 基本信息...")
print(f"    数据类型:\n{df.dtypes.to_string()}")

# ============================
# 3. 目标变量分析
# ============================
print("\n[3/6] 目标变量分析...")
TARGET_COL = "is_fault"

if TARGET_COL not in df.columns:
    # 尝试推断目标列
    possible_targets = [c for c in df.columns if "fault" in c.lower() or "label" in c.lower() or "target" in c.lower()]
    if possible_targets:
        TARGET_COL = possible_targets[0]
        print(f"    ⚠️ 目标列 '{TARGET_COL}' 不是标准 'is_fault'，使用: {TARGET_COL}")
    else:
        print(f"    ❌ 未找到目标列！可用列: {list(df.columns)}")
        TARGET_COL = None
else:
    print(f"    ✅ 找到目标列: '{TARGET_COL}'")

if TARGET_COL:
    fault_counts = df[TARGET_COL].value_counts().sort_index()
    fault_rate = df[TARGET_COL].mean()
    print(f"\n    故障分布:")
    print(f"    - 故障样本 (is_fault=1): {fault_counts.get(1, 0):,} 例")
    print(f"    - 正常样本 (is_fault=0): {fault_counts.get(0, 0):,} 例")
    print(f"    - 故障率: {fault_rate:.4f} ({fault_rate*100:.2f}%)")

    # 按旧论文设置检查
    old_paper_rate = 0.20
    print(f"\n    与旧论文声称对比:")
    print(f"    - 旧论文声称故障率: ~20%")
    print(f"    - 实际原始故障率: {fault_rate*100:.2f}%")
    if abs(fault_rate - old_paper_rate) > 0.01:
        print(f"    - ⚠️ 差异显著！旧论文可能有误")
    else:
        print(f"    - ✅ 基本一致")

# ============================
# 4. 缺失值分析
# ============================
print("\n[4/6] 缺失值分析...")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({
    "column": missing.index,
    "missing_count": missing.values,
    "missing_pct": missing_pct.values
})
missing_df = missing_df[missing_df["missing_count"] > 0].sort_values("missing_count", ascending=False)

if len(missing_df) > 0:
    print(f"    有缺失值的列 ({len(missing_df)} 列):")
    for _, row in missing_df.iterrows():
        print(f"    - {row['column']}: {row['missing_count']:,} ({row['missing_pct']}%)")
else:
    print(f"    ✅ 无缺失值")

# ============================
# 5. 数值变量统计
# ============================
print("\n[5/6] 数值变量统计...")
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if TARGET_COL and TARGET_COL in numeric_cols:
    numeric_cols.remove(TARGET_COL)

print(f"    数值特征 ({len(numeric_cols)} 个): {numeric_cols}")

stats_list = []
for col in numeric_cols:
    s = df[col].describe()
    stats_list.append({
        "column": col,
        "count": int(s["count"]),
        "mean": round(s["mean"], 4),
        "std": round(s["std"], 4),
        "min": round(s["min"], 4),
        "p25": round(s["25%"], 4),
        "p50": round(s["50%"], 4),
        "p75": round(s["75%"], 4),
        "max": round(s["max"], 4),
        "IQR": round(s["75%"] - s["25%"], 4),
        "outlier_count": int(((df[col] < (s["25%"] - 1.5 * (s["75%"] - s["25%"]))) | (df[col] > (s["75%"] + 1.5 * (s["75%"] - s["25%"])))).sum())
    })

stats_df = pd.DataFrame(stats_list)
print(f"\n    统计摘要:")
print(stats_df[["column", "mean", "std", "min", "max"]].to_string(index=False))

# ============================
# 6. 类别变量分析
# ============================
print("\n[6/6] 类别变量分析...")
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
print(f"    类别特征 ({len(cat_cols)} 个): {cat_cols}")

cat_list = []
for col in cat_cols:
    vc = df[col].value_counts()
    n_unique = df[col].nunique()
    cat_list.append({
        "column": col,
        "n_unique": n_unique,
        "top_value": vc.index[0] if len(vc) > 0 else None,
        "top_count": int(vc.iloc[0]) if len(vc) > 0 else 0,
        "top_pct": round(vc.iloc[0] / len(df) * 100, 2) if len(vc) > 0 else 0
    })
    print(f"\n    {col} ({n_unique} 个唯一值):")
    for val, cnt in vc.head(10).items():
        print(f"      - {val}: {cnt:,} ({cnt/len(df)*100:.1f}%)")

cat_df = pd.DataFrame(cat_list)

# ============================
# 保存输出文件
# ============================
print("\n" + "=" * 60)
print("保存审计结果...")

# 1. data_dictionary.csv
data_dict = pd.DataFrame({
    "column": df.columns,
    "dtype": df.dtypes.values,
    "n_unique": [df[c].nunique() for c in df.columns],
    "missing_count": missing.values,
    "missing_pct": missing_pct.values,
    "sample_values": [str(df[c].dropna().head(3).tolist()) for c in df.columns]
})
data_dict.to_csv(OUTPUT_DIR / "data_dictionary.csv", index=False)
print(f"  ✅ data_dictionary.csv")

# 2. class_distribution.csv
if TARGET_COL:
    class_dist = pd.DataFrame({
        "class": [0, 1],
        "count": [fault_counts.get(0, 0), fault_counts.get(1, 0)],
        "percentage": [fault_counts.get(0, 0)/len(df)*100, fault_counts.get(1, 0)/len(df)*100]
    })
    class_dist.to_csv(OUTPUT_DIR / "class_distribution.csv", index=False)
    print(f"  ✅ class_distribution.csv")

# 3. missingness_report.csv
missing_df.to_csv(OUTPUT_DIR / "missingness_report.csv", index=False)
print(f"  ✅ missingness_report.csv")

# 4. outlier_screening.csv
stats_df.to_csv(OUTPUT_DIR / "outlier_screening.csv", index=False)
print(f"  ✅ outlier_screening.csv")

# 5. data_audit_report.md
report_lines = [
    "# 数据审计报告 / Data Audit Report",
    "",
    f"**审计时间**: {datetime.datetime.now().isoformat()}",
    f"**数据文件**: {DATA_RAW}",
    f"**样本量**: {len(df):,}",
    f"**变量数**: {len(df.columns)}",
    "",
    "## 1. 目标变量分布",
    "",
    f"| 类别 | 样本数 | 占比 |",
    f"|---|---|---|",
    f"| 正常 (is_fault=0) | {fault_counts.get(0, 0):,} | {fault_counts.get(0, 0)/len(df)*100:.2f}% |",
    f"| 故障 (is_fault=1) | {fault_counts.get(1, 0):,} | {fault_counts.get(1, 0)/len(df)*100:.2f}% |",
    "",
    f"**原始故障率**: {fault_rate*100:.2f}%",
    "",
    "## 2. 缺失值情况",
    "",
]
if len(missing_df) > 0:
    report_lines.append("| 列名 | 缺失数 | 缺失率 |")
    report_lines.append("|---|---|---|")
    for _, row in missing_df.iterrows():
        report_lines.append(f"| {row['column']} | {row['missing_count']:,} | {row['missing_pct']}% |")
else:
    report_lines.append("✅ 无缺失值")

report_lines.extend([
    "",
    "## 3. 数值变量统计",
    "",
    "```",
    stats_df[["column", "mean", "std", "min", "max"]].to_string(index=False),
    "```",
    "",
    "## 4. 类别变量",
    "",
])
for _, row in cat_df.iterrows():
    report_lines.append(f"- **{row['column']}**: {row['n_unique']} 个唯一值 (top: {row['top_value']}, {row['top_pct']}%)")

report_lines.extend([
    "",
    "## 5. 与旧论文声称对比",
    "",
    f"- 旧论文声称: ~20% 故障率",
    f"- 实际原始故障率: {fault_rate*100:.2f}%",
])
if abs(fault_rate - 0.20) > 0.01:
    report_lines.append("- ⚠️ **差异显著**：旧论文的\"preserving inherent distribution\"描述可能不准确")
    report_lines.append("- 建议：改写为 \"We constructed a stratified experimental subset with a 20% fault ratio\"")
else:
    report_lines.append("- ✅ 基本一致")

report_lines.extend([
    "",
    "## 6. 审计结论",
    "",
])

if abs(fault_rate - 0.20) > 0.05:
    report_lines.append("⚠️ **需关注**：原始故障率与 20% 差异过大，需要在论文中明确说明实验设置")
elif abs(fault_rate - 0.20) > 0.01:
    report_lines.append("⚠️ **轻微差异**：建议补充原始数据统计表")
else:
    report_lines.append("✅ 原始故障率 ≈ 20%，旧论文设置有依据")

if len(missing_df) > 0:
    report_lines.append(f"⚠️ **有缺失值**：{len(missing_df)} 列有缺失，需在 Methods 中说明处理方式")
else:
    report_lines.append("✅ 无缺失值")

report_lines.append("")
report_lines.append("*审计完成时间：{datetime.datetime.now().isoformat()}*")

with open(OUTPUT_DIR / "data_audit_report.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))
print(f"  ✅ data_audit_report.md")

print("\n" + "=" * 60)
print("数据审计完成！")
print("=" * 60)
