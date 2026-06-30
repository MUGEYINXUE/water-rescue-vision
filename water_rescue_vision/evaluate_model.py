"""
水上救援目标检测模型评估脚本

功能：
    - 加载训练好的YOLOv11改进模型权重
    - 对验证集/测试集执行推理，收集预测和真值
    - 计算每类别 P/R/F1/mAP@0.5/mAP@0.5:0.95 指标
    - 生成P-R曲线图
    - 可选FPS基准测试
    - 生成评估报告（控制台三线表 + JSON + Markdown）
    - 支持多模型对比评估

使用示例：
    # 基本评估
    python evaluate_model.py --weights runs/train/best.pt

    # 指定数据集和输出目录
    python evaluate_model.py --weights runs/train/best.pt --data-root D:/data/mobdrone_yolo --split val --output runs/eval

    # 带FPS基准测试
    python evaluate_model.py --weights runs/train/best.pt --fps-benchmark

    # 多模型对比
    python evaluate_model.py --weights runs/train/best.pt --compare runs/train/v2/best.pt runs/train/v3/best.pt
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

# ============================================================
# 路径设置：确保项目根目录在 sys.path 中
# ============================================================
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

# ============================================================
# 项目内部模块导入
# ============================================================
from models.detector.yolo_v11 import YOLOv11WaterRescue
from models.detector.config import CLASS_ID_MAP, NUM_CLASSES, CLASS_NAMES
from datasets.sea_drones_see import SeaDronesSeeDataset
from datasets.collate import collate_fn
from evaluation.evaluator import Evaluator
from evaluation.metrics import (
    calculate_map_50,
    calculate_map_50_95,
    _match_detections,
    compute_class_metrics,
)
from evaluation.pr_curve import PRCurveGenerator
from evaluation.fps_benchmark import FPSBenchmark
from evaluation.report_generator import ReportGenerator
from evaluation.types import EvaluationResult

# ============================================================
# 日志配置
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("evaluate_model")


# ============================================================
# 工具函数
# ============================================================


def parse_args() -> argparse.Namespace:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="水上救援目标检测模型评估脚本",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 模型权重
    parser.add_argument(
        "--weights",
        type=str,
        default="",
        help="模型权重路径（默认自动搜索 runs/train/best.pt）",
    )
    # 数据集
    parser.add_argument(
        "--data-root",
        type=str,
        default="",
        help="数据集根目录（默认从 train_config.yaml 读取）",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["train", "val", "test"],
        help="评估使用的数据集划分",
    )
    # 推理参数
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="评估 batch 大小",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=640,
        help="输入图像尺寸",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="推理设备（如 cuda:0 或 cpu）",
    )
    # 输出
    parser.add_argument(
        "--output",
        type=str,
        default="runs/eval",
        help="评估结果输出目录",
    )
    # 评估阈值
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="置信度阈值",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.5,
        help="IoU 阈值（用于mAP计算）",
    )
    # 可选功能
    parser.add_argument(
        "--fps-benchmark",
        action="store_true",
        help="是否执行 FPS 基准测试",
    )
    parser.add_argument(
        "--compare",
        nargs="*",
        default=[],
        help="对比模型权重路径（多个，用于模型对比）",
    )
    # 模型结构参数
    parser.add_argument(
        "--depth-multiple",
        type=float,
        default=0.25,
        help="模型深度乘子",
    )
    parser.add_argument(
        "--width-multiple",
        type=float,
        default=0.50,
        help="模型宽度乘子",
    )

    return parser.parse_args()


def find_best_weights() -> str:
    """自动搜索最佳权重文件路径

    搜索顺序：
        1. runs/train/best.pt
        2. runs/train/weights/best.pt
        3. runs/train 下最新的 best.pt

    Returns:
        权重文件路径

    Raises:
        FileNotFoundError: 未找到权重文件
    """
    search_paths = [
        _SCRIPT_DIR / "runs" / "train" / "best.pt",
        _SCRIPT_DIR / "runs" / "train" / "weights" / "best.pt",
    ]

    # 检查直接路径
    for p in search_paths:
        if p.exists():
            logger.info("自动找到权重文件: %s", p)
            return str(p)

    # 在 runs/train 的子目录中搜索
    runs_dir = _SCRIPT_DIR / "runs" / "train"
    if runs_dir.exists():
        best_candidates = sorted(runs_dir.rglob("best.pt"), key=lambda f: f.stat().st_mtime, reverse=True)
        if best_candidates:
            logger.info("自动找到权重文件: %s", best_candidates[0])
            return str(best_candidates[0])

    raise FileNotFoundError(
        "未找到模型权重文件。请使用 --weights 参数指定权重路径，"
        "或将 best.pt 放置在 runs/train/ 目录下。"
    )


def load_data_root_from_config() -> str:
    """从 train_config.yaml 读取数据集根目录

    Returns:
        数据集根目录路径
    """
    config_path = _SCRIPT_DIR / "configs" / "train_config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(
            f"未找到训练配置文件: {config_path}\n"
            "请使用 --data-root 参数指定数据集路径。"
        )

    try:
        import yaml
        with open(str(config_path), "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        data_root = config.get("data", {}).get("data_root", "")
        if not data_root:
            raise ValueError("train_config.yaml 中未配置 data.data_root")
        logger.info("从配置文件读取数据集路径: %s", data_root)
        return data_root
    except ImportError:
        raise ImportError("需要 PyYAML 库来解析配置文件，请安装: pip install pyyaml")


def load_model(
    weights_path: str,
    device: str = "cuda:0",
    depth_multiple: float = 0.25,
    width_multiple: float = 0.50,
    conf_threshold: float = 0.25,
) -> YOLOv11WaterRescue:
    """加载模型权重并设置为评估模式

    Args:
        weights_path: 权重文件路径
        device: 推理设备
        depth_multiple: 模型深度乘子
        width_multiple: 模型宽度乘子
        conf_threshold: NMS 置信度阈值

    Returns:
        加载好权重的模型（eval模式）
    """
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"权重文件不存在: {weights_path}")

    logger.info("加载模型权重: %s", weights_path)

    # 创建模型实例
    model = YOLOv11WaterRescue(
        num_classes=NUM_CLASSES,
        depth_multiple=depth_multiple,
        width_multiple=width_multiple,
        conf_threshold=conf_threshold,
    )

    # 加载权重
    model.load_pretrained(weights_path, verbose=True)

    # 切换到评估模式并移至目标设备
    model.eval()
    model.to(device)

    # 打印模型信息
    model_info = model.get_model_info()
    logger.info(
        "模型参数量: %s (可训练: %s), FLOPs: %s",
        model_info.get("total_params_M", "N/A"),
        model_info.get("trainable_params_M", "N/A"),
        model_info.get("flops", "N/A"),
    )

    return model


def build_eval_dataset(
    data_root: str,
    split: str = "val",
    img_size: int = 640,
) -> SeaDronesSeeDataset:
    """构建评估数据集（不使用数据增强）

    Args:
        data_root: 数据集根目录
        split: 数据集划分
        img_size: 输入图像尺寸

    Returns:
        评估数据集对象
    """
    logger.info("构建评估数据集: data_root=%s, split=%s", data_root, split)
    dataset = SeaDronesSeeDataset(
        data_root=data_root,
        split=split,
        img_size=img_size,
        transform=None,  # 评估时不使用数据增强
        cache=False,
    )
    logger.info("数据集大小: %d 张图像", len(dataset))
    return dataset


def xyxy_to_cxcywh(
    boxes_xyxy: np.ndarray,
    img_w: int,
    img_h: int,
) -> np.ndarray:
    """将 xyxy 像素坐标转换为归一化的 cxcywh 格式

    Args:
        boxes_xyxy: (N, 4) 数组，格式 [x1, y1, x2, y2]，像素坐标
        img_w: 图像宽度
        img_h: 图像高度

    Returns:
        (N, 4) 数组，格式 [cx, cy, w, h]，归一化坐标
    """
    if len(boxes_xyxy) == 0:
        return np.zeros((0, 4), dtype=np.float32)

    x1, y1, x2, y2 = boxes_xyxy[:, 0], boxes_xyxy[:, 1], boxes_xyxy[:, 2], boxes_xyxy[:, 3]

    cx = ((x1 + x2) / 2.0) / img_w
    cy = ((y1 + y2) / 2.0) / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h

    return np.stack([cx, cy, w, h], axis=1).astype(np.float32)


def run_inference_on_dataset(
    model: YOLOv11WaterRescue,
    dataset: SeaDronesSeeDataset,
    device: str = "cuda:0",
    batch_size: int = 8,
    img_size: int = 640,
    conf_threshold: float = 0.25,
) -> Tuple[List[dict], List[dict]]:
    """对整个数据集执行推理，收集所有预测和真值

    将模型输出（xyxy像素坐标）和真值（归一化cxcywh）统一转换为
    评估模块所需的格式：{"bbox": (cx,cy,w,h)归一化, "class_id": int, "confidence": float}

    Args:
        model: 评估模式下的模型
        dataset: 评估数据集
        device: 推理设备
        batch_size: batch 大小
        img_size: 输入图像尺寸
        conf_threshold: 置信度过滤阈值

    Returns:
        (all_predictions, all_ground_truths) 元组
    """
    all_predictions: List[dict] = []
    all_ground_truths: List[dict] = []

    # 构建 DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,  # 评估时使用主进程加载，避免多进程问题
        pin_memory=False,
        collate_fn=collate_fn,
    )

    total_batches = len(dataloader)
    logger.info("开始推理，共 %d 个 batch", total_batches)

    inference_start = time.time()

    with torch.no_grad():
        for batch_idx, (images, annotations, meta_list) in enumerate(dataloader):
            try:
                # images: (B, 3, H, W) 已归一化到 [0,1]
                images = images.to(device)

                # 模型推理
                outputs = model(images)
                detections_list = outputs["detections"]  # List[Tensor(N,6)]

                # 处理每张图像的预测和真值
                for i in range(len(detections_list)):
                    dets = detections_list[i]  # (N, 6): [x1, y1, x2, y2, conf, cls]
                    meta = meta_list[i] if i < len(meta_list) else {}
                    ann = annotations[i]  # (max_N, 5): [class_id, cx, cy, w, h]

                    # 获取原始图像尺寸（用于坐标归一化）
                    orig_shape = meta.get("orig_shape", (img_size, img_size))
                    orig_h, orig_w = orig_shape[0], orig_shape[1]

                    # ---- 处理预测结果 ----
                    if isinstance(dets, torch.Tensor) and dets.numel() > 0:
                        dets_np = dets.cpu().numpy()

                        for det in dets_np:
                            conf = float(det[4])
                            if conf < conf_threshold:
                                continue

                            cls_id = int(det[5])
                            # xyxy 像素坐标 → 归一化 cxcywh
                            bbox_xyxy = np.array([[det[0], det[1], det[2], det[3]]])
                            # 预测框是基于 img_size 的坐标，需要按原始图像尺寸缩放
                            scale_x = orig_w / img_size
                            scale_y = orig_h / img_size
                            bbox_xyxy_scaled = bbox_xyxy.copy()
                            bbox_xyxy_scaled[0, 0] *= scale_x
                            bbox_xyxy_scaled[0, 1] *= scale_y
                            bbox_xyxy_scaled[0, 2] *= scale_x
                            bbox_xyxy_scaled[0, 3] *= scale_y

                            bbox_cxcywh = xyxy_to_cxcywh(bbox_xyxy_scaled, orig_w, orig_h)

                            all_predictions.append({
                                "bbox": tuple(bbox_cxcywh[0]),
                                "class_id": cls_id,
                                "confidence": conf,
                            })

                    # ---- 处理真值标注 ----
                    if isinstance(ann, torch.Tensor):
                        ann_np = ann.cpu().numpy()
                    elif isinstance(ann, np.ndarray):
                        ann_np = ann
                    else:
                        ann_np = np.zeros((0, 5), dtype=np.float32)

                    # 过滤零填充的标注
                    for a in ann_np:
                        class_id = int(a[0])
                        cx, cy, w, h = a[1], a[2], a[3], a[4]
                        # 跳过零填充和无效标注
                        if class_id < 0 or w <= 0 or h <= 0:
                            continue
                        # 跳过全零标注（padding）
                        if class_id == 0 and cx == 0 and cy == 0 and w == 0 and h == 0:
                            continue

                        all_ground_truths.append({
                            "bbox": (float(cx), float(cy), float(w), float(h)),
                            "class_id": class_id,
                        })

            except Exception as e:
                logger.error("Batch %d 推理失败: %s", batch_idx, e)
                continue

            # 进度报告
            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == total_batches:
                elapsed = time.time() - inference_start
                eta = elapsed / (batch_idx + 1) * (total_batches - batch_idx - 1)
                logger.info(
                    "进度: %d/%d batch, 已耗时 %.1fs, 预计剩余 %.1fs",
                    batch_idx + 1, total_batches, elapsed, eta,
                )

    total_time = time.time() - inference_start
    logger.info(
        "推理完成，共 %d 个预测，%d 个真值，耗时 %.1fs",
        len(all_predictions), len(all_ground_truths), total_time,
    )

    return all_predictions, all_ground_truths


def group_by_class(
    detections: List[dict],
    class_id_map: Dict[int, str],
) -> Dict[str, List[dict]]:
    """将检测结果按类别名称分组

    Args:
        detections: 检测结果列表
        class_id_map: 类别ID到名称的映射

    Returns:
        按类别名称分组的检测结果字典
    """
    grouped: Dict[str, List[dict]] = {}
    for det in detections:
        class_id = det.get("class_id", -1)
        class_name = class_id_map.get(class_id, f"class_{class_id}")
        if class_name not in grouped:
            grouped[class_name] = []
        grouped[class_name].append(det)
    return grouped


def print_metrics_table(
    class_metrics: Dict[str, Dict[str, Optional[float]]],
    map_50: Dict[str, Optional[float]],
    map_50_95: Dict[str, Optional[float]],
    model_name: str = "Model",
) -> None:
    """以三线表格式在控制台输出各类别指标

    Args:
        class_metrics: 每类别的 P/R/F1 指标
        map_50: mAP@0.5 结果
        map_50_95: mAP@0.5:0.95 结果
        model_name: 模型名称
    """
    # 表头
    header = f"{'类别':<12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'AP@0.5':>10} {'AP@0.5:0.95':>12}"
    sep = "─" * 68

    print(f"\n{'=' * 68}")
    print(f"  评估结果 - {model_name}")
    print(f"{'=' * 68}")
    print(header)
    print(sep)

    # 每类别指标行
    all_classes = sorted(class_metrics.keys())
    for cls_name in all_classes:
        metrics = class_metrics.get(cls_name, {})
        p = metrics.get("precision")
        r = metrics.get("recall")
        f1 = metrics.get("f1")
        ap50 = map_50.get(cls_name)
        ap5095 = map_50_95.get(cls_name)

        p_str = f"{p:.4f}" if p is not None else "N/A"
        r_str = f"{r:.4f}" if r is not None else "N/A"
        f1_str = f"{f1:.4f}" if f1 is not None else "N/A"
        ap50_str = f"{ap50:.4f}" if ap50 is not None else "N/A"
        ap5095_str = f"{ap5095:.4f}" if ap5095 is not None else "N/A"

        print(f"{cls_name:<12} {p_str:>10} {r_str:>10} {f1_str:>10} {ap50_str:>10} {ap5095_str:>12}")

    print(sep)

    # 汇总行
    map50_val = map_50.get("mAP")
    map5095_val = map_50_95.get("mAP")
    map50_str = f"{map50_val:.4f}" if map50_val is not None else "N/A"
    map5095_str = f"{map5095_val:.4f}" if map5095_val is not None else "N/A"

    print(f"{'mAP':<12} {'':>10} {'':>10} {'':>10} {map50_str:>10} {map5095_str:>12}")
    print(f"{'=' * 68}\n")


def print_comparison_table(
    model_results: Dict[str, EvaluationResult],
) -> None:
    """以三线表格式输出多模型对比结果

    Args:
        model_results: 模型名 -> 评估结果的映射
    """
    model_names = list(model_results.keys())
    if not model_names:
        return

    # 收集所有类别
    all_classes: set = set()
    for result in model_results.values():
        all_classes.update(result.class_metrics.keys())
    all_classes = sorted(all_classes)

    # mAP 对比表
    print(f"\n{'=' * 80}")
    print("  模型对比 - mAP 指标")
    print(f"{'=' * 80}")

    header = f"{'指标':<16}" + "".join(f"{name:>16}" for name in model_names)
    sep = "─" * (16 + 16 * len(model_names))
    print(header)
    print(sep)

    # mAP@0.5
    row = f"{'mAP@0.5':<16}"
    for name in model_names:
        val = model_results[name].map_50.get("mAP")
        row += f"{val:.4f}" if val is not None else f"{'N/A':>16}"
    print(row)

    # mAP@0.5:0.95
    row = f"{'mAP@0.5:0.95':<16}"
    for name in model_names:
        val = model_results[name].map_50_95.get("mAP")
        row += f"{val:.4f}" if val is not None else f"{'N/A':>16}"
    print(row)

    print(sep)

    # 每类别对比表
    for cls_name in all_classes:
        print(f"\n  类别: {cls_name}")
        print(sep)
        header = f"{'指标':<16}" + "".join(f"{name:>16}" for name in model_names)
        print(header)
        print(sep)

        for metric_name in ["precision", "recall", "f1"]:
            row = f"{metric_name.capitalize():<16}"
            for name in model_names:
                metrics = model_results[name].class_metrics.get(cls_name, {})
                val = metrics.get(metric_name)
                row += f"  {val:.4f}" if val is not None else f"  {'N/A':>14}"
            print(row)

        # AP@0.5
        row = f"{'AP@0.5':<16}"
        for name in model_names:
            val = model_results[name].map_50.get(cls_name)
            row += f"  {val:.4f}" if val is not None else f"  {'N/A':>14}"
            print(row)

        # AP@0.5:0.95
        row = f"{'AP@0.5:0.95':<16}"
        for name in model_names:
            val = model_results[name].map_50_95.get(cls_name)
            row += f"  {val:.4f}" if val is not None else f"  {'N/A':>14}"
            print(row)

        print(sep)

    print(f"{'=' * 80}\n")


def save_confusion_matrix(
    all_predictions: List[dict],
    all_ground_truths: List[dict],
    class_id_map: Dict[int, str],
    iou_threshold: float,
    output_dir: str,
    model_name: str = "Model",
) -> str:
    """生成并保存混淆矩阵图

    Args:
        all_predictions: 所有预测结果
        all_ground_truths: 所有真值
        class_id_map: 类别ID到名称的映射
        iou_threshold: IoU匹配阈值
        output_dir: 输出目录
        model_name: 模型名称

    Returns:
        保存的文件路径
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    num_classes = len(class_id_map)
    class_names = [class_id_map[i] for i in range(num_classes)]

    # 初始化混淆矩阵 (num_classes+1 行列，最后一行/列为"背景"或"未匹配")
    # 行: 真值类别, 列: 预测类别
    matrix = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int32)

    # 按类别分组
    preds_by_class = group_by_class(all_predictions, class_id_map)
    gts_by_class = group_by_class(all_ground_truths, class_id_map)

    # 对每个真值类别，匹配预测
    all_gt_classes = set()
    for gt in all_ground_truths:
        all_gt_classes.add(gt.get("class_id", -1))

    # 构建按图像分组的预测和真值（简化：全局匹配）
    tp_flags, gt_matched = _match_detections(all_predictions, all_ground_truths, iou_threshold)

    for pred_idx, pred in enumerate(all_predictions):
        pred_cls = pred.get("class_id", -1)
        if pred_cls < 0 or pred_cls >= num_classes:
            pred_col = num_classes  # 未知类别
        else:
            pred_col = pred_cls

        if tp_flags[pred_idx]:
            # TP: 预测正确
            gt_cls = -1
            # 找到匹配的真值类别
            best_iou = 0.0
            for gt_idx, gt in enumerate(all_ground_truths):
                if gt_matched[gt_idx] and gt.get("class_id") == pred_cls:
                    gt_cls = gt.get("class_id", -1)
                    break
            if gt_cls < 0 or gt_cls >= num_classes:
                gt_row = num_classes
            else:
                gt_row = gt_cls
            matrix[gt_row, pred_col] += 1
        else:
            # FP: 预测错误（预测为某类但无匹配真值）
            matrix[num_classes, pred_col] += 1

    # FN: 未匹配的真值
    for gt_idx, gt in enumerate(all_ground_truths):
        if not gt_matched[gt_idx]:
            gt_cls = gt.get("class_id", -1)
            if gt_cls < 0 or gt_cls >= num_classes:
                gt_row = num_classes
            else:
                gt_row = gt_cls
            matrix[gt_row, num_classes] += 1

    # 绘制混淆矩阵
    fig, ax = plt.subplots(figsize=(10, 8))
    display_names = class_names + ["背景/未匹配"]

    # 归一化显示（按行归一化）
    row_sums = matrix.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # 避免除零
    matrix_norm = matrix.astype(np.float32) / row_sums

    im = ax.imshow(matrix_norm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title(f"混淆矩阵 - {model_name} (IoU={iou_threshold:.2f})", fontsize=14)
    ax.set_xlabel("预测类别", fontsize=12)
    ax.set_ylabel("真值类别", fontsize=12)
    ax.set_xticks(range(len(display_names)))
    ax.set_yticks(range(len(display_names)))
    ax.set_xticklabels(display_names, rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels(display_names, fontsize=10)

    # 在每个格子中显示数值
    thresh = matrix_norm.max() / 2.0
    for i in range(matrix_norm.shape[0]):
        for j in range(matrix_norm.shape[1]):
            color = "white" if matrix_norm[i, j] > thresh else "black"
            ax.text(
                j, i, f"{matrix_norm[i, j]:.2f}\n({matrix[i, j]})",
                ha="center", va="center", color=color, fontsize=9,
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()

    filepath = os.path.join(output_dir, f"confusion_matrix_{model_name}.png")
    fig.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("混淆矩阵已保存: %s", filepath)

    return filepath


def save_results_json(
    result: EvaluationResult,
    output_dir: str,
    model_name: str = "Model",
) -> str:
    """将评估结果保存为 JSON 文件

    Args:
        result: 评估结果
        output_dir: 输出目录
        model_name: 模型名称

    Returns:
        保存的文件路径
    """
    filepath = os.path.join(output_dir, f"eval_results_{model_name}.json")

    # 转换为可序列化的字典
    result_dict = result.to_dict()

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(result_dict, f, ensure_ascii=False, indent=2)

    logger.info("JSON评估结果已保存: %s", filepath)
    return filepath


def run_fps_benchmark(
    model: YOLOv11WaterRescue,
    device: str = "cuda:0",
    input_shape: tuple = (1, 3, 640, 640),
) -> "FPSBenchmarkResult":
    """执行 FPS 基准测试

    Args:
        model: 评估模式下的模型
        device: 推理设备
        input_shape: 输入数据形状

    Returns:
        FPS 基准测试结果
    """
    logger.info("开始 FPS 基准测试...")

    def inference_fn(dummy_input: np.ndarray) -> None:
        """FPS测试用推理函数"""
        tensor = torch.from_numpy(dummy_input).to(device)
        with torch.no_grad():
            _ = model(tensor)

    benchmark = FPSBenchmark(
        num_frames=100,  # 评估时使用较少帧数
        hardware_info="",
        tensorrt_version="",
        inference_precision="fp32",
    )

    result = benchmark.run(
        inference_fn=inference_fn,
        input_shape=input_shape,
    )

    logger.info(
        "FPS基准测试完成: 平均FPS=%.2f, 最低FPS=%.2f, 标准差=%.2f",
        result.avg_fps, result.min_fps, result.fps_std,
    )

    return result


def evaluate_single_model(
    weights_path: str,
    data_root: str,
    split: str,
    batch_size: int,
    img_size: int,
    device: str,
    output_dir: str,
    conf_threshold: float,
    iou_threshold: float,
    fps_benchmark: bool,
    depth_multiple: float,
    width_multiple: float,
) -> EvaluationResult:
    """评估单个模型

    完整流程：加载模型 → 构建数据集 → 推理 → 计算指标 → 生成报告

    Args:
        weights_path: 权重文件路径
        data_root: 数据集根目录
        split: 数据集划分
        batch_size: batch 大小
        img_size: 输入图像尺寸
        device: 推理设备
        output_dir: 输出目录
        conf_threshold: 置信度阈值
        iou_threshold: IoU 阈值
        fps_benchmark: 是否执行 FPS 基准测试
        depth_multiple: 模型深度乘子
        width_multiple: 模型宽度乘子

    Returns:
        评估结果
    """
    # 模型名称（从权重路径提取）
    model_name = Path(weights_path).stem
    if model_name == "best":
        # 尝试从父目录获取更有意义的名称
        parent = Path(weights_path).parent
        model_name = parent.name if parent.name != "weights" else parent.parent.name
    # 确保模型名称合法
    model_name = model_name.replace(" ", "_").replace(".", "_")

    logger.info("=" * 60)
    logger.info("评估模型: %s", model_name)
    logger.info("权重路径: %s", weights_path)
    logger.info("=" * 60)

    # Step 1: 加载模型
    model = load_model(
        weights_path=weights_path,
        device=device,
        depth_multiple=depth_multiple,
        width_multiple=width_multiple,
        conf_threshold=conf_threshold,
    )

    # Step 2: 构建评估数据集
    dataset = build_eval_dataset(
        data_root=data_root,
        split=split,
        img_size=img_size,
    )

    if len(dataset) == 0:
        logger.error("数据集为空，终止评估。请检查数据集路径和划分是否正确。")
        return EvaluationResult(model_name=model_name)

    # Step 3: 执行推理
    all_predictions, all_ground_truths = run_inference_on_dataset(
        model=model,
        dataset=dataset,
        device=device,
        batch_size=batch_size,
        img_size=img_size,
        conf_threshold=conf_threshold,
    )

    # Step 4: 按类别分组
    preds_per_class = group_by_class(all_predictions, CLASS_ID_MAP)
    gts_per_class = group_by_class(all_ground_truths, CLASS_ID_MAP)

    # Step 5: 计算每类别的 P/R/F1
    result = EvaluationResult(model_name=model_name)
    result.total_detections = len(all_predictions)
    result.total_ground_truths = len(all_ground_truths)

    all_classes = set(preds_per_class.keys()) | set(gts_per_class.keys())
    for class_name in sorted(all_classes):
        preds = preds_per_class.get(class_name, [])
        gts = gts_per_class.get(class_name, [])

        tp_flags, gt_matched = _match_detections(preds, gts, iou_threshold)

        tp = sum(1 for f in tp_flags if f)
        fp = sum(1 for f in tp_flags if not f)
        fn = sum(1 for m in gt_matched if not m)

        metrics = compute_class_metrics(tp, fp, fn)
        result.class_metrics[class_name] = metrics

        logger.info(
            "[%s] %s: P=%.4f, R=%.4f, F1=%.4f (TP=%d, FP=%d, FN=%d)",
            model_name, class_name,
            metrics["precision"] or 0,
            metrics["recall"] or 0,
            metrics["f1"] or 0,
            tp, fp, fn,
        )

    # Step 6: 计算 mAP@0.5
    result.map_50 = calculate_map_50(preds_per_class, gts_per_class)
    logger.info(
        "[%s] mAP@0.5 = %.4f",
        model_name,
        result.map_50.get("mAP", 0) or 0,
    )

    # Step 7: 计算 mAP@0.5:0.95
    result.map_50_95 = calculate_map_50_95(preds_per_class, gts_per_class)
    logger.info(
        "[%s] mAP@0.5:0.95 = %.4f",
        model_name,
        result.map_50_95.get("mAP", 0) or 0,
    )

    # Step 8: 生成 P-R 曲线
    pr_curve_dir = os.path.join(output_dir, "pr_curves")
    os.makedirs(pr_curve_dir, exist_ok=True)
    pr_generator = PRCurveGenerator(output_dir=pr_curve_dir)
    result.pr_curve_paths = pr_generator.plot_pr_curves_all_classes(
        preds_per_class, gts_per_class,
        iou_threshold=iou_threshold,
        model_name=model_name,
    )

    # Step 9: 生成混淆矩阵
    try:
        save_confusion_matrix(
            all_predictions, all_ground_truths,
            CLASS_ID_MAP, iou_threshold,
            output_dir, model_name,
        )
    except Exception as e:
        logger.warning("混淆矩阵生成失败: %s", e)

    # Step 10: FPS 基准测试
    if fps_benchmark:
        try:
            result.fps_result = run_fps_benchmark(model, device)
        except Exception as e:
            logger.warning("FPS基准测试失败: %s", e)

    # Step 11: 控制台输出指标表格
    print_metrics_table(
        result.class_metrics,
        result.map_50,
        result.map_50_95,
        model_name,
    )

    # Step 12: 保存 JSON 结果
    save_results_json(result, output_dir, model_name)

    # Step 13: 生成 Markdown 报告
    try:
        report_gen = ReportGenerator(output_dir=output_dir)
        report_gen.generate_report(
            results=[result],
            output_name=f"eval_report_{model_name}",
            fmt="markdown",
        )
    except Exception as e:
        logger.warning("Markdown报告生成失败: %s", e)

    # 释放 GPU 内存
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


def main():
    """主函数：解析参数 → 评估模型 → 输出结果"""
    args = parse_args()

    # ---- 解析权重路径 ----
    weights_path = args.weights
    if not weights_path:
        try:
            weights_path = find_best_weights()
        except FileNotFoundError as e:
            logger.error(str(e))
            sys.exit(1)

    # ---- 解析数据集路径 ----
    data_root = args.data_root
    if not data_root:
        try:
            data_root = load_data_root_from_config()
        except (FileNotFoundError, ValueError, ImportError) as e:
            logger.error(str(e))
            sys.exit(1)

    # ---- 检查设备可用性 ----
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA 不可用，切换到 CPU 推理")
        device = "cpu"

    # ---- 创建输出目录 ----
    output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)
    logger.info("评估结果输出目录: %s", output_dir)

    # ---- 评估主模型 ----
    logger.info("开始评估主模型: %s", weights_path)
    main_result = evaluate_single_model(
        weights_path=weights_path,
        data_root=data_root,
        split=args.split,
        batch_size=args.batch_size,
        img_size=args.img_size,
        device=device,
        output_dir=output_dir,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        fps_benchmark=args.fps_benchmark,
        depth_multiple=args.depth_multiple,
        width_multiple=args.width_multiple,
    )

    # ---- 多模型对比评估 ----
    compare_weights = args.compare
    if compare_weights:
        model_results = {main_result.model_name: main_result}

        for cmp_weights in compare_weights:
            if not os.path.isfile(cmp_weights):
                logger.warning("对比模型权重不存在，跳过: %s", cmp_weights)
                continue

            logger.info("评估对比模型: %s", cmp_weights)
            try:
                cmp_result = evaluate_single_model(
                    weights_path=cmp_weights,
                    data_root=data_root,
                    split=args.split,
                    batch_size=args.batch_size,
                    img_size=args.img_size,
                    device=device,
                    output_dir=output_dir,
                    conf_threshold=args.conf,
                    iou_threshold=args.iou,
                    fps_benchmark=args.fps_benchmark,
                    depth_multiple=args.depth_multiple,
                    width_multiple=args.width_multiple,
                )
                model_results[cmp_result.model_name] = cmp_result
            except Exception as e:
                logger.error("对比模型评估失败 (%s): %s", cmp_weights, e)
                continue

        # 生成对比结果
        if len(model_results) > 1:
            print_comparison_table(model_results)

            # 生成对比报告
            try:
                report_gen = ReportGenerator(output_dir=output_dir)
                report_gen.generate_comparison_report(
                    model_results=model_results,
                    output_name="model_comparison_report",
                    fmt="markdown",
                )
            except Exception as e:
                logger.warning("对比报告生成失败: %s", e)

            # 保存对比 JSON
            comparison_dict = {}
            for name, result in model_results.items():
                comparison_dict[name] = result.to_dict()
            comparison_path = os.path.join(output_dir, "model_comparison_results.json")
            with open(comparison_path, "w", encoding="utf-8") as f:
                json.dump(comparison_dict, f, ensure_ascii=False, indent=2)
            logger.info("对比结果已保存: %s", comparison_path)

    logger.info("评估完成！结果保存在: %s", output_dir)


if __name__ == "__main__":
    main()