"""
可视化模块 - 检测结果渲染与OSD信息叠加。

实现检测结果的实时可视化，包括：
- 检测框渲染：类别颜色映射（person=红/boat=蓝/buoy=黄），2px线宽
- 标签渲染：类别名+置信度，背景填充确保可读性
- OSD信息叠加：FPS显示、时间戳、检测目标数、系统状态
"""

import datetime
import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# 类别颜色映射（BGR格式）
CLASS_COLOR_MAP: Dict[str, Tuple[int, int, int]] = {
    "person": (0, 0, 255),   # 红色
    "boat": (255, 0, 0),     # 蓝色
    "buoy": (0, 255, 255),   # 黄色
}

# 默认颜色（未知类别）
DEFAULT_COLOR: Tuple[int, int, int] = (200, 200, 200)  # 灰色

# 渲染参数
BBOX_LINE_WIDTH: int = 2
FONT_SCALE: float = 0.6
FONT_THICKNESS: int = 1
LABEL_PADDING: int = 4
OSD_FONT_SCALE: float = 0.5
OSD_FONT_THICKNESS: int = 1
OSD_MARGIN: int = 10
OSD_LINE_SPACING: int = 25


class Visualizer:
    """检测结果可视化类。

    将检测结果渲染到视频帧上，包括检测框、标签和OSD信息。

    Attributes:
        class_colors: 类别颜色映射表
        bbox_line_width: 检测框线宽
        font_scale: 标签字体缩放
        font_thickness: 标签字体粗细
        show_osd: 是否显示OSD信息
        show_confidence: 是否显示置信度
    """

    def __init__(
        self,
        class_colors: Optional[Dict[str, Tuple[int, int, int]]] = None,
        bbox_line_width: int = BBOX_LINE_WIDTH,
        font_scale: float = FONT_SCALE,
        font_thickness: int = FONT_THICKNESS,
        show_osd: bool = True,
        show_confidence: bool = True,
    ) -> None:
        """初始化可视化器。

        Args:
            class_colors: 类别颜色映射表，为None时使用默认映射
            bbox_line_width: 检测框线宽（像素）
            font_scale: 标签字体缩放
            font_thickness: 标签字体粗细
            show_osd: 是否显示OSD信息
            show_confidence: 是否显示置信度
        """
        self.class_colors: Dict[str, Tuple[int, int, int]] = (
            class_colors or CLASS_COLOR_MAP
        )
        self.bbox_line_width: int = bbox_line_width
        self.font_scale: float = font_scale
        self.font_thickness: int = font_thickness
        self.show_osd: bool = show_osd
        self.show_confidence: bool = show_confidence

    def _get_color(self, class_name: str) -> Tuple[int, int, int]:
        """获取类别对应的颜色。

        Args:
            class_name: 类别名称

        Returns:
            BGR格式的颜色元组
        """
        return self.class_colors.get(class_name, DEFAULT_COLOR)

    @staticmethod
    def _bbox_yolo_to_xyxy(
        bbox: Tuple[float, float, float, float],
        img_width: int,
        img_height: int,
    ) -> Tuple[int, int, int, int]:
        """将YOLO格式的归一化边界框转换为像素坐标的(x1, y1, x2, y2)格式。

        Args:
            bbox: YOLO格式边界框 (x_center, y_center, width, height)，归一化值
            img_width: 图像宽度
            img_height: 图像高度

        Returns:
            像素坐标的 (x1, y1, x2, y2)
        """
        x_center, y_center, w, h = bbox
        x1 = int((x_center - w / 2) * img_width)
        y1 = int((y_center - h / 2) * img_height)
        x2 = int((x_center + w / 2) * img_width)
        y2 = int((y_center + h / 2) * img_height)
        # 边界裁剪
        x1 = max(0, min(x1, img_width - 1))
        y1 = max(0, min(y1, img_height - 1))
        x2 = max(0, min(x2, img_width - 1))
        y2 = max(0, min(y2, img_height - 1))
        return x1, y1, x2, y2

    def draw_bbox(
        self,
        frame: np.ndarray,
        bbox: Tuple[float, float, float, float],
        class_name: str,
        confidence: float,
    ) -> np.ndarray:
        """在帧上绘制检测框和标签。

        Args:
            frame: 输入帧（BGR格式）
            bbox: YOLO格式归一化边界框 (x_center, y_center, width, height)
            class_name: 类别名称
            confidence: 检测置信度

        Returns:
            绘制了检测框和标签的帧
        """
        img_height, img_width = frame.shape[:2]
        x1, y1, x2, y2 = self._bbox_yolo_to_xyxy(
            bbox, img_width, img_height,
        )
        color = self._get_color(class_name)

        # 绘制检测框
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            self.bbox_line_width,
        )

        # 构建标签文本
        if self.show_confidence:
            label = f"{class_name} {confidence:.2f}"
        else:
            label = class_name

        # 计算标签尺寸
        (label_w, label_h), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            self.font_scale,
            self.font_thickness,
        )

        # 标签背景填充（确保可读性）
        label_y = max(y1 - LABEL_PADDING, label_h + LABEL_PADDING)
        cv2.rectangle(
            frame,
            (x1, label_y - label_h - LABEL_PADDING),
            (x1 + label_w + LABEL_PADDING, label_y + baseline),
            color,
            -1,  # 填充
        )

        # 标签文字（白色，确保在彩色背景上可读）
        cv2.putText(
            frame,
            label,
            (x1 + LABEL_PADDING // 2, label_y - LABEL_PADDING // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            self.font_scale,
            (255, 255, 255),  # 白色
            self.font_thickness,
            cv2.LINE_AA,
        )

        return frame

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[dict],
    ) -> np.ndarray:
        """在帧上绘制所有检测结果。

        Args:
            frame: 输入帧（BGR格式）
            detections: 检测结果列表，每个元素为字典，包含：
                - bbox: (x_center, y_center, width, height) 归一化值
                - class_name: 类别名称
                - confidence: 检测置信度

        Returns:
            绘制了所有检测结果的帧
        """
        for det in detections:
            bbox = det.get("bbox", (0, 0, 0, 0))
            class_name = det.get("class_name", "unknown")
            confidence = det.get("confidence", 0.0)
            frame = self.draw_bbox(frame, bbox, class_name, confidence)
        return frame

    def draw_osd(
        self,
        frame: np.ndarray,
        fps: float = 0.0,
        timestamp: Optional[str] = None,
        detection_count: int = 0,
        system_status: str = "RUNNING",
        extra_info: Optional[Dict[str, str]] = None,
    ) -> np.ndarray:
        """在帧上叠加OSD（On-Screen Display）信息。

        显示FPS、时间戳、检测目标数、系统状态等信息。

        Args:
            frame: 输入帧（BGR格式）
            fps: 当前帧率
            timestamp: 时间戳字符串，为None时使用当前时间
            detection_count: 检测目标数
            system_status: 系统状态文本
            extra_info: 额外显示信息字典

        Returns:
            叠加了OSD信息的帧
        """
        if not self.show_osd:
            return frame

        if timestamp is None:
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 构建OSD信息行
        osd_lines: List[str] = [
            f"FPS: {fps:.1f}",
            f"Time: {timestamp}",
            f"Objects: {detection_count}",
            f"Status: {system_status}",
        ]

        # 添加额外信息
        if extra_info:
            for key, value in extra_info.items():
                osd_lines.append(f"{key}: {value}")

        # 绘制半透明背景
        overlay = frame.copy()
        bg_height = len(osd_lines) * OSD_LINE_SPACING + 2 * OSD_MARGIN
        bg_width = 280
        cv2.rectangle(
            overlay,
            (0, 0),
            (bg_width, bg_height),
            (0, 0, 0),
            -1,
        )
        # 半透明叠加
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        # 绘制文字
        for i, line in enumerate(osd_lines):
            y = OSD_MARGIN + (i + 1) * OSD_LINE_SPACING - 5
            cv2.putText(
                frame,
                line,
                (OSD_MARGIN, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                OSD_FONT_SCALE,
                (0, 255, 0),  # 绿色
                OSD_FONT_THICKNESS,
                cv2.LINE_AA,
            )

        return frame

    def render_frame(
        self,
        frame: np.ndarray,
        detections: List[dict],
        fps: float = 0.0,
        timestamp: Optional[str] = None,
        system_status: str = "RUNNING",
        extra_info: Optional[Dict[str, str]] = None,
    ) -> np.ndarray:
        """完整渲染一帧：绘制检测结果 + OSD信息。

        这是最常用的渲染入口方法。

        Args:
            frame: 输入帧（BGR格式）
            detections: 检测结果列表
            fps: 当前帧率
            timestamp: 时间戳
            system_status: 系统状态
            extra_info: 额外OSD信息

        Returns:
            完整渲染后的帧
        """
        # 绘制检测结果
        frame = self.draw_detections(frame, detections)
        # 叠加OSD信息
        frame = self.draw_osd(
            frame,
            fps=fps,
            timestamp=timestamp,
            detection_count=len(detections),
            system_status=system_status,
            extra_info=extra_info,
        )
        return frame

    def create_legend(self, frame_width: int = 200, frame_height: int = 100) -> np.ndarray:
        """创建颜色图例图像。

        用于展示各类别对应的颜色。

        Args:
            frame_width: 图例宽度
            frame_height: 图例高度

        Returns:
            颜色图例图像（BGR格式）
        """
        legend = np.ones((frame_height, frame_width, 3), dtype=np.uint8) * 30

        y_offset = 10
        for class_name, color in self.class_colors.items():
            # 绘制颜色方块
            cv2.rectangle(
                legend,
                (10, y_offset),
                (30, y_offset + 15),
                color,
                -1,
            )
            # 绘制类别名称
            cv2.putText(
                legend,
                class_name,
                (40, y_offset + 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            y_offset += 25

        return legend