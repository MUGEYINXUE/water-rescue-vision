"""
评估模块通用数据类型定义。

将共享的数据类型提取到独立模块，避免循环导入。
"""

from dataclasses import dataclass, field
from typing import Dict, Optional

from .fps_benchmark import FPSBenchmarkResult


@dataclass
class EvaluationResult:
    """单模型评估结果。

    Attributes:
        model_name: 模型名称
        class_metrics: 每类别的P/R/F1指标
        map_50: mAP@0.5结果
        map_50_95: mAP@0.5:0.95结果
        fps_result: FPS基准测试结果
        pr_curve_paths: P-R曲线图路径
        total_detections: 总检测数
        total_ground_truths: 总真值数
    """
    model_name: str = ""
    class_metrics: Dict[str, Dict[str, Optional[float]]] = field(default_factory=dict)
    map_50: Dict[str, Optional[float]] = field(default_factory=dict)
    map_50_95: Dict[str, Optional[float]] = field(default_factory=dict)
    fps_result: Optional[FPSBenchmarkResult] = None
    pr_curve_paths: Dict[str, Optional[str]] = field(default_factory=dict)
    total_detections: int = 0
    total_ground_truths: int = 0

    def to_dict(self) -> Dict:
        """将结果转换为字典。

        Returns:
            结果字典
        """
        result = {
            "model_name": self.model_name,
            "class_metrics": {},
            "map_50": {},
            "map_50_95": {},
            "total_detections": self.total_detections,
            "total_ground_truths": self.total_ground_truths,
        }

        # 格式化类别指标
        for cls_name, metrics in self.class_metrics.items():
            result["class_metrics"][cls_name] = {
                k: (round(v, 4) if v is not None else "N/A")
                for k, v in metrics.items()
            }

        # 格式化mAP
        for k, v in self.map_50.items():
            result["map_50"][k] = round(v, 4) if v is not None else "N/A"
        for k, v in self.map_50_95.items():
            result["map_50_95"][k] = round(v, 4) if v is not None else "N/A"

        # FPS结果
        if self.fps_result is not None:
            result["fps"] = self.fps_result.to_dict()
        else:
            result["fps"] = None

        return result