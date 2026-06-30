"""
Water Rescue Vision - 评估模块
"""

from .metrics import (
    calculate_precision,
    calculate_recall,
    calculate_f1,
    calculate_ap,
    calculate_map,
    calculate_map_50,
    calculate_map_50_95,
    compute_class_metrics,
    calculate_iou,
)
from .pr_curve import PRCurveGenerator
from .fps_benchmark import FPSBenchmark, FPSBenchmarkResult
from .types import EvaluationResult
from .evaluator import Evaluator
from .report_generator import ReportGenerator

__all__ = [
    "calculate_precision",
    "calculate_recall",
    "calculate_f1",
    "calculate_ap",
    "calculate_map",
    "calculate_map_50",
    "calculate_map_50_95",
    "compute_class_metrics",
    "calculate_iou",
    "PRCurveGenerator",
    "FPSBenchmark",
    "FPSBenchmarkResult",
    "Evaluator",
    "EvaluationResult",
    "ReportGenerator",
]
