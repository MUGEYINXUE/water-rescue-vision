"""
Water Rescue Vision - 检测器模块

基于YOLOv11改进的水上目标检测模型。
"""

from .config import CLASS_NAMES, NUM_CLASSES, CLASS_ID_MAP, SDS_CLASS_MAP, SDS_ID_MAP
from .utils import (
    ObjectClass,
    BoundingBox,
    DetectionResult,
    FrameDetections,
    AlertMessage,
    compute_iou_matrix,
    nms,
)
from .metadata import ModelMetadata, TrainCheckpoint

# 模型核心组件
from .backbone import CSPDarknet, ConvBNSiLU, C2f, SPPF, Bottleneck
from .bifpn import BiFPN, BiFPNLayer, WeightedFusion
from .cbam import CBAM, ChannelAttention, SpatialAttention
from .decoupled_head import DecoupledHead, MultiScaleHead
from .yolo_v11 import YOLOv11WaterRescue

# 创新模块
from .auto_anchor import AutoAnchor
from .class_aware_loss import ClassAwareLoss
from .temporal_ensemble import TemporalEnsemble, TrackState

__all__ = [
    # 配置常量
    "CLASS_NAMES",
    "NUM_CLASSES",
    "CLASS_ID_MAP",
    "SDS_CLASS_MAP",
    "SDS_ID_MAP",
    # 数据结构
    "ObjectClass",
    "BoundingBox",
    "DetectionResult",
    "FrameDetections",
    "AlertMessage",
    "compute_iou_matrix",
    "nms",
    # 元数据
    "ModelMetadata",
    "TrainCheckpoint",
    # 骨干网络
    "CSPDarknet",
    "ConvBNSiLU",
    "C2f",
    "SPPF",
    "Bottleneck",
    # 特征融合
    "BiFPN",
    "BiFPNLayer",
    "WeightedFusion",
    # 注意力模块
    "CBAM",
    "ChannelAttention",
    "SpatialAttention",
    # 检测头
    "DecoupledHead",
    "MultiScaleHead",
    # 完整模型
    "YOLOv11WaterRescue",
    # 创新模块
    "AutoAnchor",
    "ClassAwareLoss",
    "TemporalEnsemble",
    "TrackState",
]