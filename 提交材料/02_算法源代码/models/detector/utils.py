"""
检测模型通用数据结构与工具函数

定义目标检测中使用的核心数据结构：ObjectClass枚举、BoundingBox、
DetectionResult、FrameDetections、AlertMessage等。
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple

import torch
import numpy as np


class ObjectClass(Enum):
    """目标类别枚举"""

    PERSON = 0
    BOAT = 1
    BUOY = 2

    @classmethod
    def from_name(cls, name: str) -> "ObjectClass":
        """根据类别名称获取枚举值"""
        name_map = {
            "person": cls.PERSON,
            "boat": cls.BOAT,
            "buoy": cls.BUOY,
        }
        if name not in name_map:
            raise ValueError(f"Unknown class name: {name}")
        return name_map[name]

    @classmethod
    def from_id(cls, class_id: int) -> "ObjectClass":
        """根据类别ID获取枚举值"""
        id_map = {
            0: cls.PERSON,
            1: cls.BOAT,
            2: cls.BUOY,
        }
        if class_id not in id_map:
            raise ValueError(f"Unknown class id: {class_id}")
        return id_map[class_id]

    @property
    def display_name(self) -> str:
        """获取显示名称"""
        name_map = {
            ObjectClass.PERSON: "落水者",
            ObjectClass.BOAT: "船只",
            ObjectClass.BUOY: "浮标",
        }
        return name_map.get(self, "未知")


@dataclass
class BoundingBox:
    """
    边界框数据类

    支持 xyxy (左上角+右下角) 和 xywh (中心点+宽高) 两种格式。
    内部统一使用 xyxy 格式存储。
    """

    x1: float
    y1: float
    x2: float
    y2: float

    @classmethod
    def from_xywh(cls, cx: float, cy: float, w: float, h: float) -> "BoundingBox":
        """从 xywh (中心点+宽高) 格式创建"""
        return cls(
            x1=cx - w / 2,
            y1=cy - h / 2,
            x2=cx + w / 2,
            y2=cy + h / 2,
        )

    @classmethod
    def from_xyxy(cls, x1: float, y1: float, x2: float, y2: float) -> "BoundingBox":
        """从 xyxy (左上角+右下角) 格式创建"""
        return cls(x1=x1, y1=y1, x2=x2, y2=y2)

    @classmethod
    def from_yolo_format(
        cls, cx: float, cy: float, w: float, h: float,
        img_w: int, img_h: int
    ) -> "BoundingBox":
        """从YOLO归一化格式 (cx, cy, w, h 均为0~1) 创建"""
        abs_cx = cx * img_w
        abs_cy = cy * img_h
        abs_w = w * img_w
        abs_h = h * img_h
        return cls.from_xywh(abs_cx, abs_cy, abs_w, abs_h)

    def to_xywh(self) -> Tuple[float, float, float, float]:
        """转换为 xywh 格式 (中心点+宽高)"""
        cx = (self.x1 + self.x2) / 2
        cy = (self.y1 + self.y2) / 2
        w = self.x2 - self.x1
        h = self.y2 - self.y1
        return cx, cy, w, h

    def to_yolo_format(self, img_w: int, img_h: int) -> Tuple[float, float, float, float]:
        """转换为YOLO归一化格式"""
        cx, cy, w, h = self.to_xywh()
        return cx / img_w, cy / img_h, w / img_w, h / img_h

    @property
    def width(self) -> float:
        """宽度"""
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        """高度"""
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        """面积"""
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def center(self) -> Tuple[float, float]:
        """中心点"""
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2

    def iou(self, other: "BoundingBox") -> float:
        """计算与另一个边界框的IoU"""
        inter_x1 = max(self.x1, other.x1)
        inter_y1 = max(self.y1, other.y1)
        inter_x2 = min(self.x2, other.x2)
        inter_y2 = min(self.y2, other.y2)

        inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
        union_area = self.area + other.area - inter_area

        if union_area <= 0:
            return 0.0
        return inter_area / union_area

    def clamp(self, img_w: int, img_h: int) -> "BoundingBox":
        """将边界框限制在图像范围内"""
        return BoundingBox(
            x1=max(0.0, min(self.x1, img_w)),
            y1=max(0.0, min(self.y1, img_h)),
            x2=max(0.0, min(self.x2, img_w)),
            y2=max(0.0, min(self.y2, img_h)),
        )

    def is_valid(self) -> bool:
        """检查边界框是否有效（宽高均大于0）"""
        return self.width > 0 and self.height > 0


@dataclass
class DetectionResult:
    """单个检测结果数据类"""

    # 边界框
    bbox: BoundingBox

    # 类别
    class_id: int

    # 类别名
    class_name: str

    # 置信度
    confidence: float

    # 目标类别枚举
    object_class: Optional[ObjectClass] = None

    def __post_init__(self):
        """初始化后自动设置枚举"""
        if self.object_class is None:
            try:
                self.object_class = ObjectClass.from_id(self.class_id)
            except ValueError:
                self.object_class = None

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "bbox": {
                "x1": self.bbox.x1,
                "y1": self.bbox.y1,
                "x2": self.bbox.x2,
                "y2": self.bbox.y2,
            },
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
        }

    @classmethod
    def from_tensor(
        cls, tensor: torch.Tensor, img_w: int, img_h: int
    ) -> "DetectionResult":
        """
        从模型输出张量创建检测结果

        Args:
            tensor: 形状为 [6] 的张量 (x1, y1, x2, y2, conf, class_id)
            img_w: 图像宽度
            img_h: 图像高度
        """
        x1, y1, x2, y2, conf, class_id = tensor.cpu().tolist()
        class_id = int(class_id)
        class_name = _class_id_to_name(class_id)
        bbox = BoundingBox.from_xyxy(x1, y1, x2, y2).clamp(img_w, img_h)
        return cls(
            bbox=bbox,
            class_id=class_id,
            class_name=class_name,
            confidence=conf,
        )


@dataclass
class FrameDetections:
    """单帧检测结果数据类"""

    # 帧ID
    frame_id: int

    # 时间戳（秒）
    timestamp: float

    # 检测结果列表
    detections: List[DetectionResult] = field(default_factory=list)

    # 图像宽度
    img_width: int = 0

    # 图像高度
    img_height: int = 0

    # 推理耗时（毫秒）
    inference_time_ms: float = 0.0

    @property
    def num_detections(self) -> int:
        """检测目标数量"""
        return len(self.detections)

    @property
    def person_count(self) -> int:
        """落水者数量"""
        return sum(1 for d in self.detections if d.class_id == ObjectClass.PERSON.value)

    @property
    def boat_count(self) -> int:
        """船只数量"""
        return sum(1 for d in self.detections if d.class_id == ObjectClass.BOAT.value)

    @property
    def buoy_count(self) -> int:
        """浮标数量"""
        return sum(1 for d in self.detections if d.class_id == ObjectClass.BUOY.value)

    def filter_by_confidence(self, threshold: float) -> "FrameDetections":
        """按置信度过滤检测结果"""
        filtered = [d for d in self.detections if d.confidence >= threshold]
        return FrameDetections(
            frame_id=self.frame_id,
            timestamp=self.timestamp,
            detections=filtered,
            img_width=self.img_width,
            img_height=self.img_height,
            inference_time_ms=self.inference_time_ms,
        )

    def filter_by_class(self, class_ids: List[int]) -> "FrameDetections":
        """按类别过滤检测结果"""
        filtered = [d for d in self.detections if d.class_id in class_ids]
        return FrameDetections(
            frame_id=self.frame_id,
            timestamp=self.timestamp,
            detections=filtered,
            img_width=self.img_width,
            img_height=self.img_height,
            inference_time_ms=self.inference_time_ms,
        )

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "frame_id": self.frame_id,
            "timestamp": self.timestamp,
            "detections": [d.to_dict() for d in self.detections],
            "img_width": self.img_width,
            "img_height": self.img_height,
            "inference_time_ms": self.inference_time_ms,
            "num_detections": self.num_detections,
            "person_count": self.person_count,
            "boat_count": self.boat_count,
            "buoy_count": self.buoy_count,
        }

    @classmethod
    def from_tensors(
        cls,
        tensors: torch.Tensor,
        frame_id: int,
        timestamp: float,
        img_w: int,
        img_h: int,
        inference_time_ms: float = 0.0,
    ) -> "FrameDetections":
        """
        从模型输出批量张量创建帧检测结果

        Args:
            tensors: 形状为 [N, 6] 的张量，每行 (x1, y1, x2, y2, conf, class_id)
            frame_id: 帧ID
            timestamp: 时间戳
            img_w: 图像宽度
            img_h: 图像高度
            inference_time_ms: 推理耗时
        """
        detections = []
        if tensors is not None and tensors.numel() > 0:
            for i in range(tensors.shape[0]):
                det = DetectionResult.from_tensor(tensors[i], img_w, img_h)
                detections.append(det)
        return cls(
            frame_id=frame_id,
            timestamp=timestamp,
            detections=detections,
            img_width=img_w,
            img_height=img_h,
            inference_time_ms=inference_time_ms,
        )


@dataclass
class AlertMessage:
    """告警消息数据类"""

    # 告警级别
    alert_level: str  # "critical", "warning", "info"

    # 告警类型
    alert_type: str  # "person_detected", "boat_detected", "buoy_detected"

    # 告警描述
    message: str

    # 触发告警的检测结果
    detection: Optional[DetectionResult] = None

    # 时间戳
    timestamp: float = 0.0

    # 帧ID
    frame_id: int = 0

    # 无人机GPS坐标 (lat, lon, alt)
    gps_position: Optional[Tuple[float, float, float]] = None

    # 无人机朝向 (yaw, pitch, roll)
    attitude: Optional[Tuple[float, float, float]] = None

    def to_dict(self) -> dict:
        """转换为字典"""
        result = {
            "alert_level": self.alert_level,
            "alert_type": self.alert_type,
            "message": self.message,
            "timestamp": self.timestamp,
            "frame_id": self.frame_id,
        }
        if self.detection is not None:
            result["detection"] = self.detection.to_dict()
        if self.gps_position is not None:
            result["gps_position"] = {
                "lat": self.gps_position[0],
                "lon": self.gps_position[1],
                "alt": self.gps_position[2],
            }
        if self.attitude is not None:
            result["attitude"] = {
                "yaw": self.attitude[0],
                "pitch": self.attitude[1],
                "roll": self.attitude[2],
            }
        return result

    @classmethod
    def from_detection(
        cls,
        detection: DetectionResult,
        frame_id: int,
        timestamp: float,
        gps_position: Optional[Tuple[float, float, float]] = None,
        attitude: Optional[Tuple[float, float, float]] = None,
        conf_threshold: float = 0.6,
    ) -> Optional["AlertMessage"]:
        """
        根据检测结果生成告警消息

        Args:
            detection: 检测结果
            frame_id: 帧ID
            timestamp: 时间戳
            gps_position: GPS坐标
            attitude: 无人机姿态
            conf_threshold: 告警置信度阈值

        Returns:
            AlertMessage 或 None（置信度低于阈值时不告警）
        """
        if detection.confidence < conf_threshold:
            return None

        # 根据类别确定告警级别和类型
        alert_config = {
            ObjectClass.PERSON.value: ("critical", "person_detected", "检测到落水者！"),
            ObjectClass.BOAT.value: ("info", "boat_detected", "检测到船只"),
            ObjectClass.BUOY.value: ("info", "buoy_detected", "检测到浮标"),
        }

        if detection.class_id not in alert_config:
            return None

        level, alert_type, msg = alert_config[detection.class_id]
        return cls(
            alert_level=level,
            alert_type=alert_type,
            message=msg,
            detection=detection,
            timestamp=timestamp,
            frame_id=frame_id,
            gps_position=gps_position,
            attitude=attitude,
        )


# ---- 工具函数 ----

def _class_id_to_name(class_id: int) -> str:
    """类别ID转名称"""
    name_map = {
        0: "person",
        1: "boat",
        2: "buoy",
    }
    return name_map.get(class_id, f"unknown_{class_id}")


def compute_iou_matrix(
    boxes_a: List[BoundingBox], boxes_b: List[BoundingBox]
) -> np.ndarray:
    """
    计算两组边界框的IoU矩阵

    Args:
        boxes_a: 第一组边界框
        boxes_b: 第二组边界框

    Returns:
        IoU矩阵，形状为 [len(boxes_a), len(boxes_b)]
    """
    iou_matrix = np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    for i, a in enumerate(boxes_a):
        for j, b in enumerate(boxes_b):
            iou_matrix[i, j] = a.iou(b)
    return iou_matrix


def nms(
    detections: List[DetectionResult], iou_threshold: float = 0.65
) -> List[DetectionResult]:
    """
    非极大值抑制 (NMS)

    Args:
        detections: 检测结果列表
        iou_threshold: IoU阈值

    Returns:
        过滤后的检测结果列表
    """
    if not detections:
        return []

    # 按置信度降序排序
    sorted_dets = sorted(detections, key=lambda d: d.confidence, reverse=True)
    keep = []

    while sorted_dets:
        best = sorted_dets.pop(0)
        keep.append(best)

        remaining = []
        for det in sorted_dets:
            if det.class_id != best.class_id:
                remaining.append(det)
                continue
            iou = best.bbox.iou(det.bbox)
            if iou < iou_threshold:
                remaining.append(det)
        sorted_dets = remaining

    return keep