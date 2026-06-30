"""
评估主逻辑模块 - 模型评估流程编排。

实现功能：
- evaluate(): 加载模型与测试集→执行推理→计算P/R/F1/mAP→生成P-R曲线→FPS基准测试→输出评估报告
- compare_models(): 多模型指标对比表格
- 测试集为空时终止评估并提示
"""

import logging
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .types import EvaluationResult
from .metrics import (
    calculate_precision,
    calculate_recall,
    calculate_f1,
    calculate_ap,
    calculate_map,
    calculate_map_50,
    calculate_map_50_95,
    compute_class_metrics,
    _match_detections,
)
from .pr_curve import PRCurveGenerator
from .fps_benchmark import FPSBenchmark, FPSBenchmarkResult
from .report_generator import ReportGenerator

logger = logging.getLogger(__name__)

# 默认类别名称
DEFAULT_CLASS_NAMES = {0: "person", 1: "boat", 2: "buoy"}


class Evaluator:
    """模型评估器。

    编排完整的评估流程：加载模型→推理→计算指标→生成报告。

    Attributes:
        output_dir: 评估结果输出目录
        class_names: 类别ID到名称的映射
        iou_threshold: IoU匹配阈值
        conf_threshold: 置信度阈值
    """

    def __init__(
        self,
        output_dir: str = "./eval_results",
        class_names: Optional[Dict[int, str]] = None,
        iou_threshold: float = 0.5,
        conf_threshold: float = 0.25,
    ) -> None:
        """初始化评估器。

        Args:
            output_dir: 评估结果输出目录
            class_names: 类别ID到名称的映射
            iou_threshold: IoU匹配阈值
            conf_threshold: 置信度阈值
        """
        self.output_dir: str = output_dir
        self.class_names: Dict[int, str] = class_names or DEFAULT_CLASS_NAMES
        self.iou_threshold: float = iou_threshold
        self.conf_threshold: float = conf_threshold

        # 确保输出目录存在
        os.makedirs(self.output_dir, exist_ok=True)

        # 子模块
        self._pr_curve_generator = PRCurveGenerator(
            output_dir=os.path.join(self.output_dir, "pr_curves"),
        )
        self._report_generator = ReportGenerator(
            output_dir=self.output_dir,
        )

    def _group_by_class(
        self,
        detections: List[dict],
    ) -> Dict[str, List[dict]]:
        """将检测结果按类别分组。

        Args:
            detections: 检测结果列表

        Returns:
            按类别名称分组的检测结果字典
        """
        grouped: Dict[str, List[dict]] = {}
        for det in detections:
            class_id = det.get("class_id", -1)
            class_name = self.class_names.get(class_id, f"class_{class_id}")
            if class_name not in grouped:
                grouped[class_name] = []
            grouped[class_name].append(det)
        return grouped

    def _run_inference_on_dataset(
        self,
        inference_fn: Callable,
        dataset: List[dict],
    ) -> Tuple[List[dict], List[dict]]:
        """对数据集执行推理，收集所有预测和真值。

        Args:
            inference_fn: 推理函数，接受图像输入，返回检测结果列表
            dataset: 数据集列表，每个元素包含：
                - image: 图像数据（numpy数组）
                - annotations: 真值标注列表

        Returns:
            (all_predictions, all_ground_truths) 元组
        """
        all_predictions: List[dict] = []
        all_ground_truths: List[dict] = []

        for idx, sample in enumerate(dataset):
            image = sample.get("image")
            annotations = sample.get("annotations", [])

            # 执行推理
            try:
                detections = inference_fn(image)
            except Exception as e:
                logger.error("第 %d 张图像推理失败: %s", idx, e)
                continue

            # 过滤低置信度检测
            filtered_dets = [
                d for d in detections
                if d.get("confidence", 0) >= self.conf_threshold
            ]

            all_predictions.extend(filtered_dets)
            all_ground_truths.extend(annotations)

        return all_predictions, all_ground_truths

    def evaluate(
        self,
        model_name: str,
        inference_fn: Callable,
        dataset: List[dict],
        fps_benchmark: bool = True,
        fps_inference_fn: Optional[Callable] = None,
        fps_input_shape: tuple = (1, 3, 640, 640),
        hardware_info: str = "",
        tensorrt_version: str = "",
        inference_precision: str = "fp16",
        generate_report: bool = True,
    ) -> EvaluationResult:
        """执行完整的模型评估流程。

        流程：加载模型与测试集→执行推理→计算P/R/F1/mAP→生成P-R曲线→FPS基准测试→输出评估报告

        测试集为空时终止评估并提示。

        Args:
            model_name: 模型名称
            inference_fn: 推理函数
            dataset: 测试数据集
            fps_benchmark: 是否执行FPS基准测试
            fps_inference_fn: FPS测试使用的推理函数（与inference_fn不同时指定）
            fps_input_shape: FPS测试输入形状
            hardware_info: 硬件信息
            tensorrt_version: TensorRT版本
            inference_precision: 推理精度
            generate_report: 是否生成评估报告

        Returns:
            评估结果
        """
        # 检查测试集是否为空
        if not dataset:
            logger.error("测试集为空，终止评估。请提供有效的测试数据集。")
            return EvaluationResult(model_name=model_name)

        result = EvaluationResult(model_name=model_name)

        # Step 1: 执行推理
        logger.info("[%s] 开始推理，测试集大小: %d", model_name, len(dataset))
        all_predictions, all_ground_truths = self._run_inference_on_dataset(
            inference_fn, dataset,
        )
        result.total_detections = len(all_predictions)
        result.total_ground_truths = len(all_ground_truths)
        logger.info(
            "[%s] 推理完成，检测数: %d，真值数: %d",
            model_name, result.total_detections, result.total_ground_truths,
        )

        # Step 2: 按类别分组
        preds_per_class = self._group_by_class(all_predictions)
        gts_per_class = self._group_by_class(all_ground_truths)

        # Step 3: 计算每类别的P/R/F1
        all_classes = set(preds_per_class.keys()) | set(gts_per_class.keys())
        for class_name in sorted(all_classes):
            preds = preds_per_class.get(class_name, [])
            gts = gts_per_class.get(class_name, [])

            # 匹配检测
            tp_flags, gt_matched = _match_detections(
                preds, gts, self.iou_threshold,
            )

            tp = sum(1 for f in tp_flags if f)
            fp = sum(1 for f in tp_flags if not f)
            fn = sum(1 for m in gt_matched if not m)

            metrics = compute_class_metrics(tp, fp, fn)
            result.class_metrics[class_name] = metrics

            logger.info(
                "[%s] %s: P=%.4f, R=%.4f, F1=%.4f (TP=%d, FP=%d, FN=%d)",
                model_name,
                class_name,
                metrics["precision"] or 0,
                metrics["recall"] or 0,
                metrics["f1"] or 0,
                tp, fp, fn,
            )

        # Step 4: 计算mAP@0.5
        result.map_50 = calculate_map_50(preds_per_class, gts_per_class)
        logger.info(
            "[%s] mAP@0.5 = %.4f",
            model_name,
            result.map_50.get("mAP", 0) or 0,
        )

        # Step 5: 计算mAP@0.5:0.95
        result.map_50_95 = calculate_map_50_95(preds_per_class, gts_per_class)
        logger.info(
            "[%s] mAP@0.5:0.95 = %.4f",
            model_name,
            result.map_50_95.get("mAP", 0) or 0,
        )

        # Step 6: 生成P-R曲线
        result.pr_curve_paths = self._pr_curve_generator.plot_pr_curves_all_classes(
            preds_per_class, gts_per_class,
            iou_threshold=self.iou_threshold,
            model_name=model_name,
        )

        # Step 7: FPS基准测试
        if fps_benchmark:
            bench_fn = fps_inference_fn or inference_fn
            benchmark = FPSBenchmark(
                hardware_info=hardware_info,
                tensorrt_version=tensorrt_version,
                inference_precision=inference_precision,
            )
            result.fps_result = benchmark.run(
                inference_fn=bench_fn,
                input_shape=fps_input_shape,
            )

        # Step 8: 生成评估报告
        if generate_report:
            self._report_generator.generate_report(
                results=[result],
                output_name=f"eval_report_{model_name}",
            )

        return result

    def compare_models(
        self,
        model_results: Dict[str, EvaluationResult],
        generate_report: bool = True,
    ) -> Dict[str, Any]:
        """多模型指标对比。

        生成对比表格，包含各模型在每类别上的P/R/F1/mAP指标。

        Args:
            model_results: 模型名 -> 评估结果的映射
            generate_report: 是否生成对比报告

        Returns:
            对比结果字典
        """
        if not model_results:
            logger.error("无模型评估结果，无法对比")
            return {}

        # 收集所有类别
        all_classes: set = set()
        for result in model_results.values():
            all_classes.update(result.class_metrics.keys())

        # 构建对比表格
        comparison: Dict[str, Any] = {
            "models": list(model_results.keys()),
            "classes": sorted(all_classes),
            "metrics_per_class": {},
            "map_comparison": {},
        }

        # 每类别的指标对比
        for class_name in sorted(all_classes):
            class_comparison: Dict[str, Dict] = {}
            for model_name, result in model_results.items():
                metrics = result.class_metrics.get(class_name, {})
                class_comparison[model_name] = {
                    "precision": metrics.get("precision"),
                    "recall": metrics.get("recall"),
                    "f1": metrics.get("f1"),
                }
            comparison["metrics_per_class"][class_name] = class_comparison

        # mAP对比
        for model_name, result in model_results.items():
            comparison["map_comparison"][model_name] = {
                "mAP@0.5": result.map_50.get("mAP"),
                "mAP@0.5:0.95": result.map_50_95.get("mAP"),
            }

        # FPS对比
        fps_comparison: Dict[str, Optional[Dict]] = {}
        for model_name, result in model_results.items():
            if result.fps_result is not None:
                fps_comparison[model_name] = result.fps_result.to_dict()
            else:
                fps_comparison[model_name] = None
        comparison["fps_comparison"] = fps_comparison

        # 生成对比报告
        if generate_report:
            self._report_generator.generate_comparison_report(
                model_results=model_results,
                output_name="model_comparison_report",
            )

        return comparison