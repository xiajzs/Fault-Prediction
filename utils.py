# -*- coding: utf-8 -*-
"""
src/utils.py
============
全局工具函数：seed 管理、路径配置、日志、IO 工具。

阶段 3 重构
"""

import random
import os
import logging
import hashlib
import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import json

import numpy as np
import pandas as pd


# ============================================================
# 全局 Seed 管理
# ============================================================

def set_global_seed(seed: int) -> None:
    """
    设置所有随机种子，确保可重现。

    Args:
        seed: 随机种子（int）
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def get_random_state() -> Dict[str, Any]:
    """
    获取当前随机状态，用于记录。
    """
    state = {
        "random_state": random.getstate(),
        "numpy_state": np.random.get_state(),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }
    try:
        import torch
        state["torch_state"] = torch.get_rng_state()
        state["torch_cuda_state"] = torch.cuda.get_rng_state_all()
    except ImportError:
        pass
    return state


# ============================================================
# 路径配置
# ============================================================

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
CONFIG_DIR = PROJECT_ROOT / "configs"
DATA_RAW_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
TESTS_DIR = PROJECT_ROOT / "tests"
PAPER_DIR = PROJECT_ROOT / "paper"
BACKUP_DIR = PROJECT_ROOT / "_backup"


def ensure_dirs(*dirs: Path) -> None:
    """确保目录存在，不存在则创建。"""
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def get_data_path(filename: str, relative: bool = False) -> Union[Path, str]:
    """
    获取数据文件路径。

    Args:
        filename: 文件名
        relative: 是否返回相对路径

    Returns:
        完整路径或相对路径
    """
    path = DATA_RAW_DIR / filename
    if relative:
        return path.relative_to(PROJECT_ROOT)
    return path


def get_results_path(*subpath: str, ensure: bool = True) -> Path:
    """
    获取结果目录路径。

    Args:
        *subpath: 子目录路径
        ensure: 是否确保目录存在

    Returns:
        结果路径
    """
    path = RESULTS_DIR
    for sp in subpath:
        path = path / sp
    if ensure:
        path.mkdir(parents=True, exist_ok=True)
    return path


def get_run_id(prefix: str = "") -> str:
    """
    生成唯一的 run_id。

    格式：{prefix}_{timestamp}_{hash}
    """
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    content = f"{timestamp}_{os.getpid()}_{random.random()}"
    short_hash = hashlib.md5(content.encode()).hexdigest()[:6]
    if prefix:
        return f"{prefix}_{timestamp}_{short_hash}"
    return f"{timestamp}_{short_hash}"


# ============================================================
# 日志配置
# ============================================================

def setup_logging(
    name: str = __name__,
    level: int = logging.INFO,
    log_file: Optional[Path] = None,
    format_str: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
) -> logging.Logger:
    """
    配置日志记录器。

    Args:
        name: 日志记录器名称
        level: 日志级别
        log_file: 日志文件路径（可选）
        format_str: 日志格式

    Returns:
        配置好的 Logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()

    formatter = logging.Formatter(format_str)

    # Console handler
    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(formatter)
    logger.addHandler(console)

    # File handler
    if log_file:
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except PermissionError:
            logger.warning(f"Cannot create log file {log_file}, using console only")

    return logger


def log_experiment_config(
    logger: logging.Logger,
    config: Dict[str, Any],
    run_id: str,
    exclude_keys: Optional[List[str]] = None,
) -> None:
    """
    记录实验配置到日志。

    Args:
        logger: Logger 实例
        config: 配置字典
        run_id: 实验 ID
        exclude_keys: 不记录的键（敏感信息）
    """
    exclude_keys = exclude_keys or []
    logger.info("=" * 60)
    logger.info(f"Run ID: {run_id}")
    logger.info("Experiment Configuration:")
    for key, value in config.items():
        if key not in exclude_keys:
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    logger.info(f"  {key}.{sub_key}: {sub_value}")
            else:
                logger.info(f"  {key}: {value}")
    logger.info("=" * 60)


# ============================================================
# 数据 IO 工具
# ============================================================

def load_csv(
    filepath: Union[str, Path],
    **kwargs
) -> pd.DataFrame:
    """
    读取 CSV 文件，统一封装。

    Args:
        filepath: 文件路径
        **kwargs: pandas.read_csv 的额外参数

    Returns:
        DataFrame
    """
    return pd.read_csv(filepath, **kwargs)


def save_csv(
    df: pd.DataFrame,
    filepath: Union[str, Path],
    **kwargs
) -> None:
    """
    保存 CSV 文件，统一封装。

    Args:
        df: DataFrame
        filepath: 文件路径
        **kwargs: pandas.to_csv 的额外参数
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filepath, index=False, **kwargs)


def save_json(
    obj: Any,
    filepath: Union[str, Path],
    **kwargs
) -> None:
    """保存 JSON 文件。"""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, **kwargs)


def load_json(
    filepath: Union[str, Path],
    **kwargs
) -> Any:
    """读取 JSON 文件。"""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f, **kwargs)


# ============================================================
# Pandas 工具
# ============================================================

def safe_sample(
    df: pd.DataFrame,
    n: int,
    stratify_col: Optional[str] = None,
    fault_rate: float = 0.2,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    安全分层采样，保持故障率。

    Args:
        df: 输入 DataFrame
        n: 采样数量
        stratify_col: 分层列名
        fault_rate: 目标故障率
        random_state: 随机种子

    Returns:
        采样后的 DataFrame
    """
    if stratify_col and stratify_col in df.columns:
        fault_df = df[df[stratify_col] == 1]
        nonfault_df = df[df[stratify_col] == 0]

        n_fault = int(n * fault_rate)
        n_nonfault = n - n_fault

        fault_sample = fault_df.sample(
            n=min(n_fault, len(fault_df)),
            random_state=random_state
        )
        nonfault_sample = nonfault_df.sample(
            n=min(n_nonfault, len(nonfault_df)),
            random_state=random_state
        )

        result = pd.concat([fault_sample, nonfault_sample], axis=0)
        result = result.sample(frac=1, random_state=random_state).reset_index(drop=True)
        return result
    else:
        return df.sample(n=min(n, len(df)), random_state=random_state).reset_index(drop=True)


# ============================================================
# 类不平衡处理
# ============================================================

def compute_class_weights(
    y: np.ndarray,
) -> Dict[int, float]:
    """
    计算类别权重，处理不平衡数据。

    Args:
        y: 标签数组

    Returns:
        类别权重字典 {class: weight}
    """
    from sklearn.utils.class_weight import compute_class_weight
    classes = np.unique(y)
    weights = compute_class_weight("balanced", classes=classes, y=y)
    return {cls: w for cls, w in zip(classes, weights)}


# ============================================================
# 时间工具
# ============================================================

def format_duration(seconds: float) -> str:
    """
    格式化时长。

    Args:
        seconds: 秒数

    Returns:
        格式化字符串（如 "1h 23m 45s"）
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def get_timestamp() -> str:
    """获取当前时间戳字符串。"""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
