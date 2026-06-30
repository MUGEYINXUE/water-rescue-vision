"""
检测模型元数据模块

定义模型元数据、训练检查点等数据结构。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import time

from .config import CLASS_NAMES, NUM_CLASSES, CLASS_ID_MAP


@dataclass
class ModelMetadata:
    """模型元数据，记录模型的基本信息"""

    # 模型名称
    model_name: str = "yolo_v11_water_rescue"

    # 模型架构
    architecture: str = "yolov11"

    # 输入尺寸
    input_size: int = 640

    # 类别数
    num_classes: int = NUM_CLASSES

    # 类别名称列表
    class_names: List[str] = field(default_factory=lambda: list(CLASS_NAMES))

    # 类别ID映射
    class_id_map: Dict[int, str] = field(default_factory=lambda: dict(CLASS_ID_MAP))

    # 模型版本
    version: str = "1.0.0"

    # 训练框架
    framework: str = "pytorch"

    # 优化状态（是否经过剪枝/蒸馏/量化）
    is_pruned: bool = False
    is_distilled: bool = False
    is_quantized: bool = False

    # 剪枝比例
    prune_ratio: float = 0.0

    # 量化精度
    quantize_precision: Optional[str] = None

    # 模型描述
    description: str = "Water rescue object detection model based on YOLOv11"

    # 创建时间戳
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "model_name": self.model_name,
            "architecture": self.architecture,
            "input_size": self.input_size,
            "num_classes": self.num_classes,
            "class_names": self.class_names,
            "class_id_map": self.class_id_map,
            "version": self.version,
            "framework": self.framework,
            "is_pruned": self.is_pruned,
            "is_distilled": self.is_distilled,
            "is_quantized": self.is_quantized,
            "prune_ratio": self.prune_ratio,
            "quantize_precision": self.quantize_precision,
            "description": self.description,
            "created_at": self.created_at,
        }


@dataclass
class TrainCheckpoint:
    """训练检查点数据结构"""

    # 当前epoch
    epoch: int = 0

    # 全局步数
    global_step: int = 0

    # 模型状态字典
    model_state_dict: Optional[dict] = None

    # 优化器状态字典
    optimizer_state_dict: Optional[dict] = None

    # 学习率调度器状态字典
    scheduler_state_dict: Optional[dict] = None

    # 当前学习率
    learning_rate: float = 0.001

    # 训练损失
    train_loss: float = float("inf")

    # 验证损失
    val_loss: float = float("inf")

    # 验证指标
    metrics: Dict[str, float] = field(default_factory=dict)

    # 最佳指标值
    best_metric: float = 0.0

    # 最佳指标名称
    best_metric_name: str = "mAP@0.5"

    # 模型元数据
    metadata: Optional[ModelMetadata] = None

    # 保存路径
    save_path: Optional[str] = None

    # 保存时间戳
    saved_at: float = field(default_factory=time.time)

    def is_best(self) -> bool:
        """判断是否为最佳检查点"""
        current_metric = self.metrics.get(self.best_metric_name, 0.0)
        return current_metric >= self.best_metric

    def to_dict(self) -> dict:
        """转换为字典（不包含大对象）"""
        return {
            "epoch": self.epoch,
            "global_step": self.global_step,
            "learning_rate": self.learning_rate,
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "metrics": self.metrics,
            "best_metric": self.best_metric,
            "best_metric_name": self.best_metric_name,
            "saved_at": self.saved_at,
        }
