"""
P-R曲线生成模块 - 为每类目标生成Precision-Recall曲线图。

实现功能：
- 为每类目标（person/boat/buoy）生成P-R曲线图
- 输出PNG/SVG格式，分辨率≥300DPI
- 使用matplotlib绑定
- 支持多模型P-R曲线对比
"""

import logging
import os
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # 非交互式后端
import matplotlib.pyplot as plt
import numpy as np

from .metrics import (
    calculate_ap,
    _match_detections,
)

logger = logging.getLogger(__name__)

# 类别颜色映射（与可视化模块一致）
CLASS_COLORS: Dict[str, str] = {
    "person": "#FF0000",   # 红色
    "boat": "#0000FF",     # 蓝色
    "buoy": "#FFD700",     # 黄色
}

# 默认颜色
DEFAULT_COLOR = "#808080"

# 图表参数
FIGURE_DPI = 300
FIGURE_SIZE = (8, 6)
FONT_SIZE_TITLE = 14
FONT_SIZE_LABEL = 12
FONT_SIZE_LEGEND = 10
FONT_SIZE_TICK = 10
LINE_WIDTH = 2
GRID_ALPHA = 0.3


class PRCurveGenerator:
    """P-R曲线生成器。

    为每类目标生成P-R曲线图，支持PNG/SVG格式输出。

    Attributes:
        output_dir: 输出目录
        dpi: 图像分辨率（DPI）
        figure_size: 图像尺寸（英寸）
        format: 输出格式（png/svg）
    """

    def __init__(
        self,
        output_dir: str = "./eval_results/pr_curves",
        dpi: int = FIGURE_DPI,
        figure_size: Tuple[float, float] = FIGURE_SIZE,
        fmt: str = "png",
    ) -> None:
        """初始化P-R曲线生成器。

        Args:
            output_dir: 输出目录路径
            dpi: 图像分辨率（DPI），最小300
            figure_size: 图像尺寸（宽, 高），单位英寸
            fmt: 输出格式，"png" 或 "svg"
        """
        self.output_dir: str = output_dir
        self.dpi: int = max(dpi, 300)
        self.figure_size: Tuple[float, float] = figure_size
        self.format: str = fmt.lower()

        # 确保输出目录存在
        os.makedirs(self.output_dir, exist_ok=True)

    def _compute_pr_curve(
        self,
        predictions: List[dict],
        ground_truths: List[dict],
        iou_threshold: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[float]]:
        """计算P-R曲线数据点。

        Args:
            predictions: 预测结果列表
            ground_truths: 真值列表
            iou_threshold: IoU匹配阈值

        Returns:
            (recalls, precisions, ap) 元组：
            - recalls: Recall数组
            - precisions: Precision数组
            - ap: AP值，无样本时为 None
        """
        if len(ground_truths) == 0:
            return np.array([]), np.array([]), None

        if len(predictions) == 0:
            return np.array([0.0]), np.array([0.0]), 0.0

        # 匹配预测与真值
        tp_flags, gt_matched = _match_detections(
            predictions, ground_truths, iou_threshold,
        )

        # 按置信度降序排列
        sorted_indices = sorted(
            range(len(predictions)),
            key=lambda i: predictions[i].get("confidence", 0),
            reverse=True,
        )

        # 计算累积TP和FP
        cum_tp = 0
        cum_fp = 0
        precisions_list: List[float] = []
        recalls_list: List[float] = []
        total_gt = len(ground_truths)

        for idx in sorted_indices:
            if tp_flags[idx]:
                cum_tp += 1
            else:
                cum_fp += 1

            precision = cum_tp / (cum_tp + cum_fp)
            recall = cum_tp / total_gt

            precisions_list.append(precision)
            recalls_list.append(recall)

        recalls = np.array(recalls_list)
        precisions = np.array(precisions_list)

        # 计算AP
        ap = calculate_ap(predictions, ground_truths, iou_threshold, method="all_points")

        return recalls, precisions, ap

    def _apply_envelope(self, precisions: np.ndarray) -> np.ndarray:
        """计算P-R曲线的包络线（单调递减）。

        从右到左取最大值，确保P-R曲线单调递减。

        Args:
            precisions: 原始Precision数组

        Returns:
            包络线处理后的Precision数组
        """
        envelope = precisions.copy()
        for i in range(len(envelope) - 2, -1, -1):
            envelope[i] = max(envelope[i], envelope[i + 1])
        return envelope

    def plot_pr_curve(
        self,
        class_name: str,
        predictions: List[dict],
        ground_truths: List[dict],
        iou_threshold: float = 0.5,
        model_name: str = "Model",
        save: bool = True,
    ) -> Optional[str]:
        """为单个类别绘制P-R曲线。

        Args:
            class_name: 类别名称
            predictions: 预测结果列表
            ground_truths: 真值列表
            iou_threshold: IoU匹配阈值
            model_name: 模型名称（用于图例）
            save: 是否保存到文件

        Returns:
            保存的文件路径，未保存时返回 None
        """
        recalls, precisions, ap = self._compute_pr_curve(
            predictions, ground_truths, iou_threshold,
        )

        if len(recalls) == 0:
            logger.warning("类别 %s 无样本，跳过P-R曲线生成", class_name)
            return None

        # 应用包络线
        envelope_precisions = self._apply_envelope(precisions)

        # 创建图形
        fig, ax = plt.subplots(figsize=self.figure_size)

        color = CLASS_COLORS.get(class_name, DEFAULT_COLOR)

        # 绘制P-R曲线
        ax.plot(
            recalls,
            envelope_precisions,
            color=color,
            linewidth=LINE_WIDTH,
            label=f"{model_name} - {class_name} (AP={ap:.4f})" if ap is not None
            else f"{model_name} - {class_name} (AP=N/A)",
        )

        # 填充曲线下面积
        ax.fill_between(
            recalls,
            envelope_precisions,
            alpha=0.15,
            color=color,
        )

        # 设置坐标轴
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("Recall", fontsize=FONT_SIZE_LABEL)
        ax.set_ylabel("Precision", fontsize=FONT_SIZE_LABEL)
        ax.set_title(
            f"P-R Curve - {class_name} (IoU={iou_threshold:.2f})",
            fontsize=FONT_SIZE_TITLE,
        )
        ax.tick_params(labelsize=FONT_SIZE_TICK)
        ax.grid(True, alpha=GRID_ALPHA)
        ax.legend(fontsize=FONT_SIZE_LEGEND, loc="lower left")

        # 保存文件
        filepath = None
        if save:
            filepath = os.path.join(
                self.output_dir,
                f"pr_curve_{class_name}_iou{iou_threshold:.2f}.{self.format}",
            )
            fig.savefig(
                filepath,
                dpi=self.dpi,
                bbox_inches="tight",
                format=self.format,
            )
            logger.info("P-R曲线已保存: %s", filepath)

        plt.close(fig)
        return filepath

    def plot_pr_curves_all_classes(
        self,
        predictions_per_class: Dict[str, List[dict]],
        ground_truths_per_class: Dict[str, List[dict]],
        iou_threshold: float = 0.5,
        model_name: str = "Model",
        save: bool = True,
    ) -> Dict[str, Optional[str]]:
        """为所有类别绘制P-R曲线（单图多线）。

        Args:
            predictions_per_class: 按类别分组的预测结果
            ground_truths_per_class: 按类别分组的真值
            iou_threshold: IoU匹配阈值
            model_name: 模型名称
            save: 是否保存到文件

        Returns:
            字典：类别名 -> 文件路径
        """
        fig, ax = plt.subplots(figsize=self.figure_size)
        saved_paths: Dict[str, Optional[str]] = {}

        for class_name in sorted(predictions_per_class.keys()):
            preds = predictions_per_class.get(class_name, [])
            gts = ground_truths_per_class.get(class_name, [])

            recalls, precisions, ap = self._compute_pr_curve(
                preds, gts, iou_threshold,
            )

            if len(recalls) == 0:
                saved_paths[class_name] = None
                continue

            envelope_precisions = self._apply_envelope(precisions)
            color = CLASS_COLORS.get(class_name, DEFAULT_COLOR)

            ax.plot(
                recalls,
                envelope_precisions,
                color=color,
                linewidth=LINE_WIDTH,
                label=f"{class_name} (AP={ap:.4f})" if ap is not None
                else f"{class_name} (AP=N/A)",
            )

        # 设置坐标轴
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("Recall", fontsize=FONT_SIZE_LABEL)
        ax.set_ylabel("Precision", fontsize=FONT_SIZE_LABEL)
        ax.set_title(
            f"P-R Curves - All Classes (IoU={iou_threshold:.2f})",
            fontsize=FONT_SIZE_TITLE,
        )
        ax.tick_params(labelsize=FONT_SIZE_TICK)
        ax.grid(True, alpha=GRID_ALPHA)
        ax.legend(fontsize=FONT_SIZE_LEGEND, loc="lower left")

        # 保存合并图
        if save:
            filepath = os.path.join(
                self.output_dir,
                f"pr_curve_all_classes_iou{iou_threshold:.2f}.{self.format}",
            )
            fig.savefig(
                filepath,
                dpi=self.dpi,
                bbox_inches="tight",
                format=self.format,
            )
            logger.info("合并P-R曲线已保存: %s", filepath)

        plt.close(fig)

        # 同时为每个类别单独保存
        for class_name in sorted(predictions_per_class.keys()):
            preds = predictions_per_class.get(class_name, [])
            gts = ground_truths_per_class.get(class_name, [])
            path = self.plot_pr_curve(
                class_name, preds, gts, iou_threshold, model_name, save,
            )
            saved_paths[class_name] = path

        return saved_paths

    def plot_multi_model_pr_curves(
        self,
        class_name: str,
        model_predictions: Dict[str, List[dict]],
        ground_truths: List[dict],
        iou_threshold: float = 0.5,
        save: bool = True,
    ) -> Optional[str]:
        """为同一类别绘制多模型P-R曲线对比图。

        Args:
            class_name: 类别名称
            model_predictions: 模型名 -> 预测结果列表 的映射
            ground_truths: 真值列表
            iou_threshold: IoU匹配阈值
            save: 是否保存到文件

        Returns:
            保存的文件路径
        """
        fig, ax = plt.subplots(figsize=self.figure_size)

        colors = ["#FF0000", "#0000FF", "#00FF00", "#FF00FF", "#FFA500", "#00FFFF"]

        for idx, (model_name, preds) in enumerate(model_predictions.items()):
            recalls, precisions, ap = self._compute_pr_curve(
                preds, ground_truths, iou_threshold,
            )

            if len(recalls) == 0:
                continue

            envelope_precisions = self._apply_envelope(precisions)
            color = colors[idx % len(colors)]

            ax.plot(
                recalls,
                envelope_precisions,
                color=color,
                linewidth=LINE_WIDTH,
                label=f"{model_name} (AP={ap:.4f})" if ap is not None
                else f"{model_name} (AP=N/A)",
            )

        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("Recall", fontsize=FONT_SIZE_LABEL)
        ax.set_ylabel("Precision", fontsize=FONT_SIZE_LABEL)
        ax.set_title(
            f"P-R Curve Comparison - {class_name} (IoU={iou_threshold:.2f})",
            fontsize=FONT_SIZE_TITLE,
        )
        ax.tick_params(labelsize=FONT_SIZE_TICK)
        ax.grid(True, alpha=GRID_ALPHA)
        ax.legend(fontsize=FONT_SIZE_LEGEND, loc="lower left")

        filepath = None
        if save:
            filepath = os.path.join(
                self.output_dir,
                f"pr_curve_compare_{class_name}_iou{iou_threshold:.2f}.{self.format}",
            )
            fig.savefig(
                filepath,
                dpi=self.dpi,
                bbox_inches="tight",
                format=self.format,
            )
            logger.info("多模型P-R曲线已保存: %s", filepath)

        plt.close(fig)
        return filepath