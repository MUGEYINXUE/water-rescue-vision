"""
评估指标计算模块 - 目标检测P/R/F1/AP/mAP计算。

实现目标检测评估的核心指标计算函数：
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- F1 = 2 * P * R / (P + R)
- AP: P-R曲线下面积（11点插值法 + 全点法）
- mAP@0.5 与 mAP@0.5:0.95
- 某类目标无样本时标记为 N/A
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# IoU阈值常量
IOU_THRESHOLD_05 = 0.5
IOU_THRESHOLDS_05_095 = np.arange(0.5, 1.0, 0.05)

# 11点插值的Recall采样点
ELEVEN_POINT_RECALLS = np.linspace(0, 1, 11)


def calculate_iou(
    box1: Tuple[float, float, float, float],
    box2: Tuple[float, float, float, float],
) -> float:
    """计算两个边界框的IoU（交并比）。

    边界框格式为 (x_center, y_center, width, height)，归一化坐标。

    Args:
        box1: 第一个边界框
        box2: 第二个边界框

    Returns:
        IoU值，范围 [0.0, 1.0]
    """
    # 转换为 (x1, y1, x2, y2) 格式
    x1_1 = box1[0] - box1[2] / 2
    y1_1 = box1[1] - box1[3] / 2
    x2_1 = box1[0] + box1[2] / 2
    y2_1 = box1[1] + box1[3] / 2

    x1_2 = box2[0] - box2[2] / 2
    y1_2 = box2[1] - box2[3] / 2
    x2_2 = box2[0] + box2[2] / 2
    y2_2 = box2[1] + box2[3] / 2

    # 计算交集
    inter_x1 = max(x1_1, x1_2)
    inter_y1 = max(y1_1, y1_2)
    inter_x2 = min(x2_1, x2_2)
    inter_y2 = min(y2_1, y2_2)

    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)

    # 计算并集
    area1 = box1[2] * box1[3]
    area2 = box2[2] * box2[3]
    union_area = area1 + area2 - inter_area

    if union_area <= 0:
        return 0.0

    return inter_area / union_area


def calculate_precision(tp: int, fp: int) -> Optional[float]:
    """计算精确率 Precision。

    Precision = TP / (TP + FP)

    当 TP + FP = 0 时返回 None（标记为 N/A）。

    Args:
        tp: 真正例数量
        fp: 假正例数量

    Returns:
        精确率值，无样本时返回 None
    """
    denominator = tp + fp
    if denominator == 0:
        return None
    return tp / denominator


def calculate_recall(tp: int, fn: int) -> Optional[float]:
    """计算召回率 Recall。

    Recall = TP / (TP + FN)

    当 TP + FN = 0 时返回 None（标记为 N/A）。

    Args:
        tp: 真正例数量
        fn: 假反例数量

    Returns:
        召回率值，无样本时返回 None
    """
    denominator = tp + fn
    if denominator == 0:
        return None
    return tp / denominator


def calculate_f1(precision: Optional[float], recall: Optional[float]) -> Optional[float]:
    """计算F1分数。

    F1 = 2 * P * R / (P + R)

    当 Precision 或 Recall 为 None（无样本）时返回 None。

    Args:
        precision: 精确率
        recall: 召回率

    Returns:
        F1分数值，无样本时返回 None
    """
    if precision is None or recall is None:
        return None
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _match_detections(
    predictions: List[dict],
    ground_truths: List[dict],
    iou_threshold: float,
) -> Tuple[List[bool], List[bool]]:
    """将预测结果与真值进行匹配。

    对每个预测框，找到与其IoU最大的未匹配真值框。
    如果IoU超过阈值且类别匹配，则标记为TP，否则为FP。
    未被匹配的真值标记为FN。

    Args:
        predictions: 预测结果列表，每个元素包含：
            - bbox: (x_center, y_center, width, height)
            - class_id: 类别ID
            - confidence: 置信度
        ground_truths: 真值列表，每个元素包含：
            - bbox: (x_center, y_center, width, height)
            - class_id: 类别ID
        iou_threshold: IoU匹配阈值

    Returns:
        (tp_flags, gt_matched) 元组：
        - tp_flags: 每个预测是否为TP的标志列表
        - gt_matched: 每个真值是否被匹配的标志列表
    """
    # 按置信度降序排列预测
    sorted_preds = sorted(
        enumerate(predictions),
        key=lambda x: x[1].get("confidence", 0),
        reverse=True,
    )

    tp_flags = [False] * len(predictions)
    gt_matched = [False] * len(ground_truths)

    for pred_idx, pred in sorted_preds:
        pred_bbox = pred.get("bbox", (0, 0, 0, 0))
        pred_class = pred.get("class_id", -1)

        best_iou = 0.0
        best_gt_idx = -1

        for gt_idx, gt in enumerate(ground_truths):
            if gt_matched[gt_idx]:
                continue
            gt_bbox = gt.get("bbox", (0, 0, 0, 0))
            gt_class = gt.get("class_id", -1)

            # 类别必须匹配
            if pred_class != gt_class:
                continue

            iou = calculate_iou(pred_bbox, gt_bbox)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_iou >= iou_threshold and best_gt_idx >= 0:
            tp_flags[pred_idx] = True
            gt_matched[best_gt_idx] = True
        else:
            tp_flags[pred_idx] = False

    return tp_flags, gt_matched


def calculate_ap(
    predictions: List[dict],
    ground_truths: List[dict],
    iou_threshold: float = IOU_THRESHOLD_05,
    method: str = "all_points",
) -> Optional[float]:
    """计算单类别的AP（Average Precision）。

    支持两种计算方法：
    - "all_points": 全点法，计算P-R曲线下面积
    - "11_points": 11点插值法，在11个Recall采样点插值

    当该类别无真值样本时返回 None（标记为 N/A）。

    Args:
        predictions: 预测结果列表
        ground_truths: 真值列表
        iou_threshold: IoU匹配阈值
        method: AP计算方法，"all_points" 或 "11_points"

    Returns:
        AP值，无样本时返回 None
    """
    if len(ground_truths) == 0:
        return None

    if len(predictions) == 0:
        # 有真值但无预测，AP=0
        return 0.0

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
    precisions: List[float] = []
    recalls: List[float] = []
    total_gt = len(ground_truths)

    for idx in sorted_indices:
        if tp_flags[idx]:
            cum_tp += 1
        else:
            cum_fp += 1

        precision = cum_tp / (cum_tp + cum_fp)
        recall = cum_tp / total_gt

        precisions.append(precision)
        recalls.append(recall)

    if method == "11_points":
        return _calculate_ap_11_points(precisions, recalls)
    else:
        return _calculate_ap_all_points(precisions, recalls)


def _calculate_ap_11_points(
    precisions: List[float],
    recalls: List[float],
) -> float:
    """使用11点插值法计算AP。

    在Recall = [0, 0.1, 0.2, ..., 1.0] 的11个采样点上，
    取该Recall值对应的最大Precision，然后求平均。

    Args:
        precisions: 精确率列表
        recalls: 召回率列表

    Returns:
        11点插值法计算的AP值
    """
    ap = 0.0
    for r_threshold in ELEVEN_POINT_RECALLS:
        # 找到Recall >= r_threshold时的最大Precision
        max_precision = 0.0
        for p, r in zip(precisions, recalls):
            if r >= r_threshold:
                max_precision = max(max_precision, p)
        ap += max_precision

    return ap / len(ELEVEN_POINT_RECALLS)


def _calculate_ap_all_points(
    precisions: List[float],
    recalls: List[float],
) -> float:
    """使用全点法计算AP。

    计算P-R曲线下面积，使用单调递减的包络线。

    Args:
        precisions: 精确率列表
        recalls: 召回率列表

    Returns:
        全点法计算的AP值
    """
    if not precisions:
        return 0.0

    # 在每个Recall点取其后所有点的最大Precision（包络线）
    precisions = np.array(precisions)
    recalls = np.array(recalls)

    # 添加起始点 (recall=0, precision=1)
    precisions = np.concatenate([[1.0], precisions])
    recalls = np.concatenate([[0.0], recalls])

    # 计算包络线：从右到左取最大值
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    # 计算面积（梯形法）
    indices = np.where(recalls[1:] != recalls[:-1])[0]
    ap = np.sum(
        (recalls[indices + 1] - recalls[indices]) * precisions[indices + 1]
    )

    return float(ap)


def calculate_map(
    predictions_per_class: Dict[str, List[dict]],
    ground_truths_per_class: Dict[str, List[dict]],
    iou_threshold: float = IOU_THRESHOLD_05,
    method: str = "all_points",
) -> Dict[str, Optional[float]]:
    """计算mAP（mean Average Precision）。

    对每个类别计算AP，然后取平均值。
    某类目标无样本时标记为 N/A（None），不参与平均值计算。

    Args:
        predictions_per_class: 按类别分组的预测结果
        ground_truths_per_class: 按类别分组的真值
        iou_threshold: IoU匹配阈值
        method: AP计算方法

    Returns:
        字典，包含：
        - 每个类别的AP值
        - "mAP": 所有有效类别AP的平均值
    """
    all_classes = set(predictions_per_class.keys()) | set(ground_truths_per_class.keys())
    results: Dict[str, Optional[float]] = {}

    valid_aps: List[float] = []

    for class_name in sorted(all_classes):
        preds = predictions_per_class.get(class_name, [])
        gts = ground_truths_per_class.get(class_name, [])

        ap = calculate_ap(preds, gts, iou_threshold, method)
        results[class_name] = ap

        if ap is not None:
            valid_aps.append(ap)

    # 计算mAP（仅对有效类别取平均）
    if valid_aps:
        results["mAP"] = sum(valid_aps) / len(valid_aps)
    else:
        results["mAP"] = None

    return results


def calculate_map_50(
    predictions_per_class: Dict[str, List[dict]],
    ground_truths_per_class: Dict[str, List[dict]],
    method: str = "all_points",
) -> Dict[str, Optional[float]]:
    """计算mAP@0.5。

    IoU阈值为0.5时的mAP。

    Args:
        predictions_per_class: 按类别分组的预测结果
        ground_truths_per_class: 按类别分组的真值
        method: AP计算方法

    Returns:
        mAP@0.5 结果字典
    """
    return calculate_map(
        predictions_per_class,
        ground_truths_per_class,
        iou_threshold=IOU_THRESHOLD_05,
        method=method,
    )


def calculate_map_50_95(
    predictions_per_class: Dict[str, List[dict]],
    ground_truths_per_class: Dict[str, List[dict]],
    method: str = "all_points",
) -> Dict[str, Optional[float]]:
    """计算mAP@0.5:0.95。

    在IoU阈值从0.5到0.95（步长0.05）的10个阈值下
    分别计算mAP，然后取平均值。

    Args:
        predictions_per_class: 按类别分组的预测结果
        ground_truths_per_class: 按类别分组的真值
        method: AP计算方法

    Returns:
        mAP@0.5:0.95 结果字典
    """
    all_classes = set(predictions_per_class.keys()) | set(ground_truths_per_class.keys())

    # 在每个IoU阈值下计算每类AP
    class_aps_per_threshold: Dict[str, List[float]] = {
        cls: [] for cls in all_classes
    }

    for iou_threshold in IOU_THRESHOLDS_05_095:
        iou_threshold_rounded = round(float(iou_threshold), 2)
        results = calculate_map(
            predictions_per_class,
            ground_truths_per_class,
            iou_threshold=iou_threshold_rounded,
            method=method,
        )

        for class_name in all_classes:
            ap = results.get(class_name)
            if ap is not None:
                class_aps_per_threshold[class_name].append(ap)

    # 计算每个类别在所有IoU阈值下的平均AP
    final_results: Dict[str, Optional[float]] = {}
    valid_aps: List[float] = []

    for class_name in sorted(all_classes):
        aps = class_aps_per_threshold.get(class_name, [])
        if aps:
            avg_ap = sum(aps) / len(aps)
            final_results[class_name] = avg_ap
            valid_aps.append(avg_ap)
        else:
            final_results[class_name] = None

    # 计算总体mAP
    if valid_aps:
        final_results["mAP"] = sum(valid_aps) / len(valid_aps)
    else:
        final_results["mAP"] = None

    return final_results


def compute_class_metrics(
    tp: int,
    fp: int,
    fn: int,
) -> Dict[str, Optional[float]]:
    """计算单个类别的完整指标。

    一次性计算 Precision、Recall、F1。

    Args:
        tp: 真正例数量
        fp: 假正例数量
        fn: 假反例数量

    Returns:
        包含 precision, recall, f1 的字典
    """
    precision = calculate_precision(tp, fp)
    recall = calculate_recall(tp, fn)
    f1 = calculate_f1(precision, recall)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }