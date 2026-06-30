"""
Water Rescue Vision - 系统集成模块

包含视频采集、推理引擎、结果传输、可视化等子系统。
"""

from .capture import VideoCapture
from .transmit import ResultTransmitter, DetectionAlertMessage
from .visualize import Visualizer
from .inference import TensorRTInferenceEngine, DetectionResult

__all__ = [
    "VideoCapture",
    "ResultTransmitter",
    "DetectionAlertMessage",
    "Visualizer",
    "TensorRTInferenceEngine",
    "DetectionResult",
]
