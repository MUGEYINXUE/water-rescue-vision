"""
Water Rescue Vision - 训练器模块

包含训练主循环、回调管理和验证逻辑。
"""

from .callbacks import (
    EarlyStoppingCallback,
    CheckpointCallback,
    LoggingCallback,
    compute_config_hash,
)
from .trainer import Trainer, LinearWarmupScheduler

__all__ = [
    "Trainer",
    "LinearWarmupScheduler",
    "EarlyStoppingCallback",
    "CheckpointCallback",
    "LoggingCallback",
    "compute_config_hash",
]