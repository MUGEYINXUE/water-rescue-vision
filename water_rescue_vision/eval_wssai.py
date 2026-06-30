"""
Water-Scene Sliced Attention Inference (WSSAI) 评估脚本

创新点：
1. 切片推理提升小目标召回 - SAHI (Slicing Aided Hyper Inference)
2. 水域感知的空间加权融合 - Water-Scene Spatial Weighted Fusion
3. 自适应切片策略 - Adaptive Slicing Strategy

核心思路：
    不改变模型架构，100%保留COCO预训练权重。
    在推理阶段进行创新：
    - 标准SAHI只是切片+合并，没有场景感知
    - WSSAI利用"水上救援目标集中在水域"的先验知识
    - 对切片结果应用水域感知的空间加权融合

评估对比：
    1. 标准推理 (baseline)
    2. 降低置信度阈值推理
    3. SAHI切片推理
    4. WSSAI水域感知切片推理
    5. 大图推理 (imgsz=1280)

使用方法：
    python eval_wssai.py
    python eval_wssai.py --conf 0.15
    python eval_wssai.py --slice-size 320 --overlap 0.25
"""

import sys
import os
import time
import multiprocessing
import warnings
import json
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional

warnings.filterwarnings('ignore')
os.environ['YOLO_VERBOSE'] = 'False'

if __name__ == '__main__':
    multiprocessing.freeze_support()

    # ============================================================
    # 参数解析
    # ============================================================
    parser = argparse.ArgumentParser(description='WSSAI评估脚本')
    parser.add_argument('--conf', type=float, default=0.25, help='置信度阈值')
    parser.add_argument('--slice-size', type=int, default=320, help='切片大小')
    parser.add_argument('--overlap', type=float, default=0.2, help='切片重叠比例')
    parser.add_argument('--imgsz', type=int, default=640, help='推理输入尺寸')
    parser.add_argument('--skip-large', action='store_true', help='跳过大图推理(防OOM)')
    parser.add_argument('--skip-standard-val', action='store_true', help='跳过标准ultralytics val(节省时间)')
    parser.add_argument('--sample', type=int, default=0, help='采样评估数量(0=全部, >0=采样N张)')
    parser.add_argument('--skip-conf-sweep', action='store_true', help='跳过置信度扫描(节省时间)')
    args = parser.parse_args()

    # ============================================================
    # 路径配置
    # ============================================================
    PROJECT_ROOT = Path(r'D:/0硕士/研1/2025_2026/智能建造大赛/project/water_rescue_vision')
    DATABASE_ROOT = Path(r'D:/0硕士/研1/2025_2026/智能建造大赛/project/database')
    DATASET_YAML = str(DATABASE_ROOT / 'mobdrone_yolo_enhanced' / 'dataset.yaml')
    VAL_IMG_DIR = DATABASE_ROOT / 'mobdrone_yolo_enhanced' / 'images' / 'val'
    VAL_LBL_DIR = DATABASE_ROOT / 'mobdrone_yolo_enhanced' / 'labels' / 'val'

    # 模型权重路径
    MODEL_PATH = str(PROJECT_ROOT / 'runs' / 'ultralytics' / 'loop_r2_yolo11n_cbam_fixed' / 'weights' / 'best.pt')

    # 注册自定义模块 - 使用importlib直接导入避免触发__init__.py
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "ultralytics_custom_modules",
        str(PROJECT_ROOT / "models" / "detector" / "ultralytics_custom_modules.py")
    )
    custom_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(custom_mod)
    custom_mod.register_custom_modules()

    import numpy as np
    import cv2
    import torch
    from ultralytics import YOLO

    # ============================================================
    # 参数配置
    # ============================================================
    CONF_THRESHOLD = args.conf
    SLICE_SIZE = args.slice_size
    OVERLAP_RATIO = args.overlap
    IMGSZ = args.imgsz
    IOU_THRESHOLD = 0.5         # mAP评估IoU阈值
    NMS_IOU = 0.45              # 合并后NMS的IoU阈值
    MAX_DET = 300               # 最大检测数

    # 类别名称
    CLASS_NAMES = ['person', 'boat', 'surfboard', 'wood', 'life_buoy']
    NUM_CLASSES = 5

    print("=" * 70)
    print("Water-Scene Sliced Attention Inference (WSSAI) 评估")
    print("=" * 70)
    print(f"[INFO] 模型路径: {MODEL_PATH}")
    print(f"[INFO] 验证集图像目录: {VAL_IMG_DIR}")
    print(f"[INFO] 置信度阈值: {CONF_THRESHOLD}")
    print(f"[INFO] 切片大小: {SLICE_SIZE}")
    print(f"[INFO] 重叠比例: {OVERLAP_RATIO}")
    print(f"[INFO] 推理尺寸: {IMGSZ}")

    # 检查CUDA
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[INFO] 使用设备: {device}")
    if device == 'cuda':
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[INFO] GPU显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # 检查模型
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] 模型文件不存在: {MODEL_PATH}")
        sys.exit(1)

    model = YOLO(MODEL_PATH)

    # 收集验证集图像
    img_extensions = ('.PNG', '.png', '.jpg', '.jpeg', '.bmp')
    val_images = []
    for ext in img_extensions:
        val_images.extend(sorted(VAL_IMG_DIR.glob(f'*{ext}')))
    val_images = sorted(set(val_images))

    print(f"[INFO] 验证集图像数量: {len(val_images)}")
    if len(val_images) == 0:
        print("[ERROR] 未找到验证集图像")
        sys.exit(1)

    # 采样评估（加速SAHI/WSSAI评估）
    if args.sample > 0 and args.sample < len(val_images):
        np.random.seed(42)
        indices = np.random.choice(len(val_images), args.sample, replace=False)
        indices = sorted(indices)
        val_images = [val_images[i] for i in indices]
        print(f"[INFO] 采样评估: 从{len(val_images)}张中采样{args.sample}张")

    # ============================================================
    # 工具函数
    # ============================================================
    def read_image(img_path: Path) -> Optional[np.ndarray]:
        """读取图像，支持中文路径"""
        try:
            buf = np.fromfile(str(img_path), dtype=np.uint8)
            image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        except Exception:
            image = cv2.imread(str(img_path))
        return image

    def read_yolo_labels(label_path: Path, img_w: int, img_h: int) -> List[Dict]:
        """读取YOLO格式的标注文件"""
        labels = []
        if not label_path.exists():
            return labels
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                cx = float(parts[1]) * img_w
                cy = float(parts[2]) * img_h
                w = float(parts[3]) * img_w
                h = float(parts[4]) * img_h
                x1 = cx - w / 2
                y1 = cy - h / 2
                x2 = cx + w / 2
                y2 = cy + h / 2
                labels.append({'bbox': [x1, y1, x2, y2], 'cls': cls_id})
        return labels

    def compute_iou(box1: List[float], box2: List[float]) -> float:
        """计算两个框的IoU"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter
        return inter / (union + 1e-6)

    def compute_ap(recall: List[float], precision: List[float]) -> float:
        """计算AP（11点插值法）"""
        recall = np.array(recall)
        precision = np.array(precision)
        ap = 0.0
        for t in np.arange(0, 1.1, 0.1):
            mask = recall >= t
            if np.any(mask):
                ap += np.max(precision[mask]) / 11.0
        return ap

    def nms_detections(detections: List[Dict], iou_threshold: float = 0.45) -> List[Dict]:
        """对检测结果执行NMS"""
        if len(detections) == 0:
            return []
        result = []
        for cls_id in range(NUM_CLASSES):
            cls_dets = [d for d in detections if d['cls'] == cls_id]
            if len(cls_dets) == 0:
                continue
            cls_dets.sort(key=lambda x: x['conf'], reverse=True)
            boxes = np.array([d['bbox'] for d in cls_dets])
            scores = np.array([d['conf'] for d in cls_dets])
            x1 = boxes[:, 0]; y1 = boxes[:, 1]
            x2 = boxes[:, 2]; y2 = boxes[:, 3]
            areas = (x2 - x1) * (y2 - y1)
            keep = []
            order = scores.argsort()[::-1]
            while order.size > 0:
                i = order[0]
                keep.append(i)
                if order.size == 1:
                    break
                xx1 = np.maximum(x1[i], x1[order[1:]])
                yy1 = np.maximum(y1[i], y1[order[1:]])
                xx2 = np.minimum(x2[i], x2[order[1:]])
                yy2 = np.minimum(y2[i], y2[order[1:]])
                inter_w = np.maximum(0, xx2 - xx1)
                inter_h = np.maximum(0, yy2 - yy1)
                inter_area = inter_w * inter_h
                iou = inter_area / (areas[i] + areas[order[1:]] - inter_area + 1e-6)
                inds = np.where(iou <= iou_threshold)[0]
                order = order[inds + 1]
            result.extend([cls_dets[i] for i in keep])
        return result

    def evaluate_detections(
        all_predictions: Dict[str, List[Dict]],
        all_ground_truths: Dict[str, List[Dict]],
        iou_threshold: float = 0.5,
    ) -> Dict:
        """评估检测结果"""
        class_results = {}
        for cls_id in range(NUM_CLASSES):
            cls_name = CLASS_NAMES[cls_id]
            all_preds = []
            all_gts = []
            num_gt = 0
            for img_name in all_ground_truths:
                gts = [g for g in all_ground_truths[img_name] if g['cls'] == cls_id]
                preds = [p for p in all_predictions.get(img_name, []) if p['cls'] == cls_id]
                num_gt += len(gts)
                for pred in preds:
                    all_preds.append({'bbox': pred['bbox'], 'conf': pred['conf'],
                                      'img_name': img_name, 'matched': False})
                for gt in gts:
                    all_gts.append({'bbox': gt['bbox'], 'img_name': img_name, 'matched': False})
            all_preds.sort(key=lambda x: x['conf'], reverse=True)
            tp = np.zeros(len(all_preds))
            fp = np.zeros(len(all_preds))
            for pred_idx, pred in enumerate(all_preds):
                best_iou = 0.0
                best_gt_idx = -1
                for gt_idx, gt in enumerate(all_gts):
                    if gt['img_name'] != pred['img_name'] or gt['matched']:
                        continue
                    iou = compute_iou(pred['bbox'], gt['bbox'])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx
                if best_iou >= iou_threshold and best_gt_idx >= 0:
                    tp[pred_idx] = 1
                    all_gts[best_gt_idx]['matched'] = True
                else:
                    fp[pred_idx] = 1
            cum_tp = np.cumsum(tp)
            cum_fp = np.cumsum(fp)
            precision = cum_tp / (cum_tp + cum_fp + 1e-6)
            recall = cum_tp / (num_gt + 1e-6)
            ap = compute_ap(recall.tolist(), precision.tolist()) if num_gt > 0 else 0.0
            final_precision = float(precision[-1]) if len(precision) > 0 else 0.0
            final_recall = float(recall[-1]) if len(recall) > 0 and num_gt > 0 else 0.0
            class_results[cls_name] = {
                'AP': ap, 'Precision': final_precision, 'Recall': final_recall,
                'num_gt': num_gt, 'num_pred': len(all_preds),
                'num_tp': int(cum_tp[-1]) if len(cum_tp) > 0 else 0,
            }
        mAP = np.mean([r['AP'] for r in class_results.values()])
        mean_precision = np.mean([r['Precision'] for r in class_results.values()])
        mean_recall = np.mean([r['Recall'] for r in class_results.values()])
        return {
            'mAP@0.5': mAP, 'mean_Precision': mean_precision, 'mean_Recall': mean_recall,
            'per_class': class_results,
        }

    # ============================================================
    # SAHI切片推理
    # ============================================================
    def sliced_predict(
        model: YOLO,
        image: np.ndarray,
        slice_size: int = 320,
        overlap: float = 0.2,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
    ) -> List[Dict]:
        """手动SAHI切片推理

        将大图切成小块分别推理，再将局部坐标转换为全局坐标，
        最后通过NMS去重合并。
        """
        h, w = image.shape[:2]
        stride = int(slice_size * (1 - overlap))
        if stride <= 0:
            stride = slice_size // 2

        all_detections = []

        for y_start in range(0, h, stride):
            for x_start in range(0, w, stride):
                y_end = min(y_start + slice_size, h)
                x_end = min(x_start + slice_size, w)
                crop_h = y_end - y_start
                crop_w = x_end - x_start
                if crop_h < slice_size // 2 or crop_w < slice_size // 2:
                    continue
                crop = image[y_start:y_end, x_start:x_end]
                results = model.predict(crop, verbose=False, imgsz=imgsz, conf=conf, iou=iou)
                for r in results:
                    if r.boxes is None or len(r.boxes) == 0:
                        continue
                    for box in r.boxes:
                        bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy()
                        confidence = float(box.conf[0].cpu().numpy())
                        cls_id = int(box.cls[0].cpu().numpy())
                        global_x1 = max(0, min(float(bx1 + x_start), w))
                        global_y1 = max(0, min(float(by1 + y_start), h))
                        global_x2 = max(0, min(float(bx2 + x_start), w))
                        global_y2 = max(0, min(float(by2 + y_start), h))
                        bw = global_x2 - global_x1
                        bh = global_y2 - global_y1
                        if bw < 2 or bh < 2:
                            continue
                        all_detections.append({
                            'bbox': [global_x1, global_y1, global_x2, global_y2],
                            'conf': confidence,
                            'cls': cls_id,
                        })

        if len(all_detections) > 0:
            all_detections = nms_detections(all_detections, iou_threshold=iou)
        return all_detections

    # ============================================================
    # WSSAI: 水域感知切片推理
    # ============================================================
    def estimate_water_region(image: np.ndarray) -> Optional[np.ndarray]:
        """估计图像中的水域区域

        利用水域在无人机视角下的特征：
        - 水域通常在图像下半部分
        - 水域颜色偏蓝/绿/暗色
        - 水域纹理均匀

        Returns:
            水域概率掩码 (H, W)，值域[0, 1]，1表示水域概率高
        """
        h, w = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # 水域颜色特征（蓝色/深绿色/暗色）
        # 蓝色水域
        lower_blue = np.array([85, 30, 30])
        upper_blue = np.array([135, 255, 255])
        mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

        # 深绿色水域
        lower_green = np.array([35, 30, 20])
        upper_green = np.array([85, 255, 200])
        mask_green = cv2.inRange(hsv, lower_green, upper_green)

        # 暗色水域（深水）
        lower_dark = np.array([0, 0, 0])
        upper_dark = np.array([180, 80, 100])
        mask_dark = cv2.inRange(hsv, lower_dark, upper_dark)

        # 合并水域掩码
        water_mask = cv2.bitwise_or(mask_blue, mask_green)
        water_mask = cv2.bitwise_or(water_mask, mask_dark)

        # 形态学操作去噪
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        water_mask = cv2.morphologyEx(water_mask, cv2.MORPH_CLOSE, kernel)
        water_mask = cv2.morphologyEx(water_mask, cv2.MORPH_OPEN, kernel)

        # 高斯模糊平滑
        water_prob = cv2.GaussianBlur(water_mask.astype(np.float32), (31, 31), 0) / 255.0

        # 空间先验：水域通常在图像下半部分
        y_coords = np.linspace(0.3, 1.0, h).reshape(-1, 1)
        spatial_prior = np.broadcast_to(y_coords, (h, w))
        water_prob = water_prob * 0.7 + spatial_prior * 0.3

        # 归一化到[0, 1]
        water_prob = np.clip(water_prob, 0, 1)

        return water_prob

    def compute_water_weight(
        bbox: List[float],
        water_prob: np.ndarray,
        img_h: int,
        img_w: int,
    ) -> float:
        """计算检测框的水域权重

        基于检测框中心区域在水域概率掩码中的值，
        给予靠近水域中心的检测更高的置信度权重。

        Args:
            bbox: [x1, y1, x2, y2]
            water_prob: 水域概率掩码 (H, W)
            img_h: 图像高度
            img_w: 图像宽度

        Returns:
            水域权重，范围[0.8, 1.2]
        """
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        # 采样框中心区域的水域概率
        margin_x = max(1, int((x2 - x1) * 0.2))
        margin_y = max(1, int((y2 - y1) * 0.2))
        sx1 = max(0, int(cx - margin_x))
        sy1 = max(0, int(cy - margin_y))
        sx2 = min(img_w, int(cx + margin_x))
        sy2 = min(img_h, int(cy + margin_y))

        if sx2 <= sx1 or sy2 <= sy1:
            return 1.0

        region_prob = water_prob[sy1:sy2, sx1:sx2]
        mean_water_prob = float(np.mean(region_prob))

        # 水域权重映射：水域概率高 → 权重高
        # 使用sigmoid-like映射，权重范围[0.8, 1.2]
        # water_prob=0 → weight=0.8, water_prob=0.5 → weight=1.0, water_prob=1.0 → weight=1.2
        weight = 0.8 + 0.4 * mean_water_prob

        return weight

    def adaptive_slice_params(
        image: np.ndarray,
        water_prob: np.ndarray,
        base_slice_size: int = 320,
        base_overlap: float = 0.2,
    ) -> Tuple[int, float]:
        """自适应切片策略

        根据图像中水域占比自动调整切片大小和重叠率：
        - 水域占比高 → 使用更小的切片和更大的重叠率（水域中目标更小更密集）
        - 水域占比低 → 使用更大的切片和更小的重叠率（陆地区域目标较大）

        Args:
            image: 输入图像
            water_prob: 水域概率掩码
            base_slice_size: 基础切片大小
            base_overlap: 基础重叠率

        Returns:
            (slice_size, overlap_ratio)
        """
        h, w = image.shape[:2]
        water_ratio = float(np.mean(water_prob > 0.5))

        # 水域占比高 → 更小切片、更大重叠
        if water_ratio > 0.6:
            slice_size = int(base_slice_size * 0.75)   # 240
            overlap = min(0.35, base_overlap + 0.15)
        elif water_ratio > 0.3:
            slice_size = int(base_slice_size * 0.875)   # 280
            overlap = min(0.30, base_overlap + 0.10)
        else:
            slice_size = base_slice_size
            overlap = base_overlap

        # 确保切片大小合理
        slice_size = max(160, min(slice_size, min(h, w)))
        overlap = max(0.1, min(overlap, 0.5))

        return slice_size, overlap

    def wssai_predict(
        model: YOLO,
        image: np.ndarray,
        base_slice_size: int = 320,
        base_overlap: float = 0.2,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        enable_water_fusion: bool = True,
        enable_adaptive_slice: bool = True,
    ) -> List[Dict]:
        """WSSAI水域感知切片推理

        创新流程：
        1. 估计图像中的水域区域
        2. 根据水域占比自适应调整切片参数
        3. 执行切片推理
        4. 对检测结果应用水域感知空间加权融合
        5. NMS合并

        Args:
            model: YOLO模型
            image: 输入图像
            base_slice_size: 基础切片大小
            base_overlap: 基础重叠率
            conf: 置信度阈值
            iou: NMS IoU阈值
            imgsz: 推理输入尺寸
            enable_water_fusion: 是否启用水域感知融合
            enable_adaptive_slice: 是否启用自适应切片

        Returns:
            检测结果列表
        """
        h, w = image.shape[:2]

        # Step 1: 估计水域区域
        water_prob = estimate_water_region(image)

        # Step 2: 自适应切片参数
        if enable_adaptive_slice:
            slice_size, overlap = adaptive_slice_params(
                image, water_prob, base_slice_size, base_overlap
            )
        else:
            slice_size = base_slice_size
            overlap = base_overlap

        # Step 3: 切片推理
        stride = int(slice_size * (1 - overlap))
        if stride <= 0:
            stride = slice_size // 2

        all_detections = []

        for y_start in range(0, h, stride):
            for x_start in range(0, w, stride):
                y_end = min(y_start + slice_size, h)
                x_end = min(x_start + slice_size, w)
                crop_h = y_end - y_start
                crop_w = x_end - x_start
                if crop_h < slice_size // 2 or crop_w < slice_size // 2:
                    continue
                crop = image[y_start:y_end, x_start:x_end]
                results = model.predict(crop, verbose=False, imgsz=imgsz, conf=conf, iou=iou)
                for r in results:
                    if r.boxes is None or len(r.boxes) == 0:
                        continue
                    for box in r.boxes:
                        bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy()
                        confidence = float(box.conf[0].cpu().numpy())
                        cls_id = int(box.cls[0].cpu().numpy())
                        global_x1 = max(0, min(float(bx1 + x_start), w))
                        global_y1 = max(0, min(float(by1 + y_start), h))
                        global_x2 = max(0, min(float(bx2 + x_start), w))
                        global_y2 = max(0, min(float(by2 + y_start), h))
                        bw = global_x2 - global_x1
                        bh = global_y2 - global_y1
                        if bw < 2 or bh < 2:
                            continue
                        all_detections.append({
                            'bbox': [global_x1, global_y1, global_x2, global_y2],
                            'conf': confidence,
                            'cls': cls_id,
                        })

        # Step 4: 水域感知空间加权融合
        if enable_water_fusion and len(all_detections) > 0:
            for det in all_detections:
                water_weight = compute_water_weight(det['bbox'], water_prob, h, w)
                det['conf'] = det['conf'] * water_weight
                det['water_weight'] = water_weight

        # Step 5: NMS合并
        if len(all_detections) > 0:
            all_detections = nms_detections(all_detections, iou_threshold=iou)

        return all_detections

    # ============================================================
    # 1. 标准推理评估 (使用ultralytics val)
    # ============================================================
    print("\n" + "=" * 70)
    print("1. 标准推理评估 (ultralytics val)")
    print("=" * 70)

    if not args.skip_standard_val:
        std_metrics = model.val(data=DATASET_YAML, conf=CONF_THRESHOLD, imgsz=IMGSZ, batch=16)
        print(f"  mAP@0.5:      {std_metrics.box.map50:.4f}")
        print(f"  mAP@0.5:0.95: {std_metrics.box.map:.4f}")
        print(f"  Precision:     {std_metrics.box.mp:.4f}")
        print(f"  Recall:        {std_metrics.box.mr:.4f}")
        std_map50 = std_metrics.box.map50
        std_mr = std_metrics.box.mr
    else:
        print("  [跳过] 使用已有结果: mAP50=0.6490, Recall=0.6322")
        std_map50 = 0.6490
        std_mr = 0.6322

    # ============================================================
    # 2. 读取真值标注
    # ============================================================
    print("\n" + "-" * 50)
    print("2. 读取验证集真值标注")
    print("-" * 50)

    ground_truths = {}
    total_gt_per_class = {name: 0 for name in CLASS_NAMES}

    for img_path in val_images:
        img_name = img_path.stem
        label_path = VAL_LBL_DIR / (img_name + '.txt')
        image = read_image(img_path)
        if image is None:
            continue
        img_h, img_w = image.shape[:2]
        labels = read_yolo_labels(label_path, img_w, img_h)
        ground_truths[img_name] = labels
        for label in labels:
            cls_name = CLASS_NAMES[label['cls']]
            total_gt_per_class[cls_name] += 1

    print(f"  真值标注统计:")
    for name, count in total_gt_per_class.items():
        print(f"    {name}: {count}个实例")

    # ============================================================
    # 3. 标准推理 (手动评估)
    # ============================================================
    print("\n" + "=" * 70)
    print("3. 标准推理 (手动评估)")
    print("=" * 70)

    standard_predictions = {}
    standard_time = 0.0

    for idx, img_path in enumerate(val_images):
        img_name = img_path.stem
        image = read_image(img_path)
        if image is None:
            continue

        t0 = time.time()
        results = model.predict(image, verbose=False, imgsz=IMGSZ, conf=CONF_THRESHOLD, iou=NMS_IOU)
        standard_time += time.time() - t0

        dets = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                dets.append({'bbox': [float(x1), float(y1), float(x2), float(y2)], 'conf': conf, 'cls': cls_id})

        standard_predictions[img_name] = dets
        if (idx + 1) % 20 == 0 or (idx + 1) == len(val_images):
            print(f"  进度: [{idx+1}/{len(val_images)}] {img_name}: {len(dets)}个检测")

    print(f"  标准推理总耗时: {standard_time:.2f}s, 平均: {standard_time/len(val_images):.3f}s/图")

    # ============================================================
    # 4. 降低置信度阈值推理
    # ============================================================
    print("\n" + "=" * 70)
    print("4. 不同置信度阈值的对比")
    print("=" * 70)

    conf_results_dict = {}
    for conf_val in [0.25, 0.20, 0.15, 0.10]:
        conf_predictions = {}
        for img_path in val_images:
            img_name = img_path.stem
            image = read_image(img_path)
            if image is None:
                continue
            results = model.predict(image, verbose=False, imgsz=IMGSZ, conf=conf_val, iou=NMS_IOU)
            dets = []
            for r in results:
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    cls_id = int(box.cls[0].cpu().numpy())
                    dets.append({'bbox': [float(x1), float(y1), float(x2), float(y2)], 'conf': conf, 'cls': cls_id})
            conf_predictions[img_name] = dets

        conf_eval = evaluate_detections(conf_predictions, ground_truths, IOU_THRESHOLD)
        conf_results_dict[conf_val] = conf_eval

        person_recall = conf_eval['per_class']['person']['Recall']
        wood_recall = conf_eval['per_class']['wood']['Recall']
        print(f"  conf={conf_val:.2f}: mAP50={conf_eval['mAP@0.5']:.4f}, "
              f"person_R={person_recall:.4f}, wood_R={wood_recall:.4f}, "
              f"mean_R={conf_eval['mean_Recall']:.4f}")

    # ============================================================
    # 5. SAHI切片推理
    # ============================================================
    print("\n" + "=" * 70)
    print(f"5. SAHI切片推理 (slice_size={SLICE_SIZE}, overlap={OVERLAP_RATIO})")
    print("=" * 70)

    sahi_predictions = {}
    sahi_time = 0.0

    for idx, img_path in enumerate(val_images):
        img_name = img_path.stem
        image = read_image(img_path)
        if image is None:
            continue

        t0 = time.time()
        dets = sliced_predict(
            model, image,
            slice_size=SLICE_SIZE,
            overlap=OVERLAP_RATIO,
            conf=CONF_THRESHOLD,
            iou=NMS_IOU,
            imgsz=IMGSZ,
        )
        sahi_time += time.time() - t0
        sahi_predictions[img_name] = dets

        if (idx + 1) % 20 == 0 or (idx + 1) == len(val_images):
            print(f"  进度: [{idx+1}/{len(val_images)}] {img_name}: {len(dets)}个检测")

    print(f"  SAHI推理总耗时: {sahi_time:.2f}s, 平均: {sahi_time/len(val_images):.3f}s/图")

    # ============================================================
    # 6. WSSAI水域感知切片推理
    # ============================================================
    print("\n" + "=" * 70)
    print("6. WSSAI水域感知切片推理")
    print("=" * 70)

    wssai_predictions = {}
    wssai_time = 0.0

    for idx, img_path in enumerate(val_images):
        img_name = img_path.stem
        image = read_image(img_path)
        if image is None:
            continue

        t0 = time.time()
        dets = wssai_predict(
            model, image,
            base_slice_size=SLICE_SIZE,
            base_overlap=OVERLAP_RATIO,
            conf=CONF_THRESHOLD,
            iou=NMS_IOU,
            imgsz=IMGSZ,
            enable_water_fusion=True,
            enable_adaptive_slice=True,
        )
        wssai_time += time.time() - t0
        wssai_predictions[img_name] = dets

        if (idx + 1) % 20 == 0 or (idx + 1) == len(val_images):
            print(f"  进度: [{idx+1}/{len(val_images)}] {img_name}: {len(dets)}个检测")

    print(f"  WSSAI推理总耗时: {wssai_time:.2f}s, 平均: {wssai_time/len(val_images):.3f}s/图")

    # ============================================================
    # 7. 大图推理 (imgsz=1280)
    # ============================================================
    large_map50 = None
    large_mr = None

    if not args.skip_large:
        print("\n" + "=" * 70)
        print("7. 大图推理 (imgsz=1280)")
        print("=" * 70)

        try:
            large_predictions = {}
            large_time = 0.0

            for idx, img_path in enumerate(val_images):
                img_name = img_path.stem
                image = read_image(img_path)
                if image is None:
                    continue

                t0 = time.time()
                results = model.predict(image, verbose=False, imgsz=1280, conf=CONF_THRESHOLD, iou=NMS_IOU)
                large_time += time.time() - t0

                dets = []
                for r in results:
                    if r.boxes is None or len(r.boxes) == 0:
                        continue
                    for box in r.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = float(box.conf[0].cpu().numpy())
                        cls_id = int(box.cls[0].cpu().numpy())
                        dets.append({'bbox': [float(x1), float(y1), float(x2), float(y2)], 'conf': conf, 'cls': cls_id})

                large_predictions[img_name] = dets
                if (idx + 1) % 20 == 0 or (idx + 1) == len(val_images):
                    print(f"  进度: [{idx+1}/{len(val_images)}] {img_name}: {len(dets)}个检测")

            print(f"  大图推理总耗时: {large_time:.2f}s, 平均: {large_time/len(val_images):.3f}s/图")

            large_eval = evaluate_detections(large_predictions, ground_truths, IOU_THRESHOLD)
            large_map50 = large_eval['mAP@0.5']
            large_mr = large_eval['mean_Recall']
            print(f"  大图推理 mAP@0.5: {large_map50:.4f}")
            print(f"  大图推理 Recall:   {large_mr:.4f}")

        except Exception as e:
            print(f"  大图推理出错(可能OOM): {e}")
    else:
        print("\n  [跳过] 大图推理")

    # ============================================================
    # 8. 评估结果对比
    # ============================================================
    print("\n" + "=" * 70)
    print("8. 评估结果综合对比")
    print("=" * 70)

    # 标准推理评估
    standard_eval = evaluate_detections(standard_predictions, ground_truths, IOU_THRESHOLD)

    # SAHI推理评估
    sahi_eval = evaluate_detections(sahi_predictions, ground_truths, IOU_THRESHOLD)

    # WSSAI推理评估
    wssai_eval = evaluate_detections(wssai_predictions, ground_truths, IOU_THRESHOLD)

    # 打印对比表
    print(f"\n{'=' * 100}")
    print(f"  评估结果对比 - 标准推理 vs SAHI vs WSSAI")
    print(f"{'=' * 100}")
    print(f"  {'类别':<12} {'标准AP50':>10} {'SAHI AP50':>10} {'WSSAI AP50':>11} {'标准R':>8} {'SAHI R':>8} {'WSSAI R':>9}")
    print(f"  {'-' * 80}")

    for cls_name in CLASS_NAMES:
        s_ap = standard_eval['per_class'][cls_name]['AP']
        h_ap = sahi_eval['per_class'][cls_name]['AP']
        w_ap = wssai_eval['per_class'][cls_name]['AP']
        s_r = standard_eval['per_class'][cls_name]['Recall']
        h_r = sahi_eval['per_class'][cls_name]['Recall']
        w_r = wssai_eval['per_class'][cls_name]['Recall']
        print(f"  {cls_name:<12} {s_ap:>10.4f} {h_ap:>10.4f} {w_ap:>11.4f} {s_r:>8.4f} {h_r:>8.4f} {w_r:>9.4f}")

    print(f"  {'-' * 80}")
    s_map = standard_eval['mAP@0.5']
    h_map = sahi_eval['mAP@0.5']
    w_map = wssai_eval['mAP@0.5']
    s_mr = standard_eval['mean_Recall']
    h_mr = sahi_eval['mean_Recall']
    w_mr = wssai_eval['mean_Recall']
    print(f"  {'mAP@0.5':<12} {s_map:>10.4f} {h_map:>10.4f} {w_map:>11.4f} {s_mr:>8.4f} {h_mr:>8.4f} {w_mr:>9.4f}")
    print(f"{'=' * 100}")

    # ---- 检测数量对比 ----
    print(f"\n  检测数量对比:")
    print(f"  {'类别':<12} {'真值':>8} {'标准':>8} {'SAHI':>8} {'WSSAI':>8} {'标准TP':>8} {'SAHI TP':>8} {'WSSAI TP':>9}")
    print(f"  {'-' * 80}")

    for cls_name in CLASS_NAMES:
        num_gt = standard_eval['per_class'][cls_name]['num_gt']
        s_pred = standard_eval['per_class'][cls_name]['num_pred']
        h_pred = sahi_eval['per_class'][cls_name]['num_pred']
        w_pred = wssai_eval['per_class'][cls_name]['num_pred']
        s_tp = standard_eval['per_class'][cls_name]['num_tp']
        h_tp = sahi_eval['per_class'][cls_name]['num_tp']
        w_tp = wssai_eval['per_class'][cls_name]['num_tp']
        print(f"  {cls_name:<12} {num_gt:>8} {s_pred:>8} {h_pred:>8} {w_pred:>8} {s_tp:>8} {h_tp:>8} {w_tp:>9}")

    # ---- 速度对比 ----
    print(f"\n  速度对比:")
    print(f"  标准推理: {standard_time:.2f}s ({len(val_images)/standard_time:.1f} FPS)")
    print(f"  SAHI推理: {sahi_time:.2f}s ({len(val_images)/sahi_time:.1f} FPS)")
    print(f"  WSSAI推理: {wssai_time:.2f}s ({len(val_images)/wssai_time:.1f} FPS)")
    print(f"  SAHI/标准速度比: {sahi_time/standard_time:.2f}x")
    print(f"  WSSAI/标准速度比: {wssai_time/standard_time:.2f}x")

    # ---- 提升幅度 ----
    print(f"\n  提升幅度:")
    sahi_map_delta = h_map - s_map
    wssai_map_delta = w_map - s_map
    sahi_recall_delta = h_mr - s_mr
    wssai_recall_delta = w_mr - s_mr
    print(f"  SAHI mAP50提升:  {sahi_map_delta:+.4f} ({sahi_map_delta/s_map*100:+.1f}%)")
    print(f"  WSSAI mAP50提升: {wssai_map_delta:+.4f} ({wssai_map_delta/s_map*100:+.1f}%)")
    print(f"  SAHI Recall提升:  {sahi_recall_delta:+.4f} ({sahi_recall_delta/s_mr*100:+.1f}%)")
    print(f"  WSSAI Recall提升: {wssai_recall_delta:+.4f} ({wssai_recall_delta/s_mr*100:+.1f}%)")

    # ============================================================
    # 9. 保存结果
    # ============================================================
    output_dir = PROJECT_ROOT / 'runs' / 'wssai_eval'
    output_dir.mkdir(parents=True, exist_ok=True)

    result_json = {
        'standard': {
            'mAP@0.5': float(standard_eval['mAP@0.5']),
            'mean_Precision': float(standard_eval['mean_Precision']),
            'mean_Recall': float(standard_eval['mean_Recall']),
            'per_class': {k: {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv
                              for kk, vv in v.items()}
                          for k, v in standard_eval['per_class'].items()},
            'total_time': float(standard_time),
        },
        'sahi': {
            'mAP@0.5': float(sahi_eval['mAP@0.5']),
            'mean_Precision': float(sahi_eval['mean_Precision']),
            'mean_Recall': float(sahi_eval['mean_Recall']),
            'per_class': {k: {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv
                              for kk, vv in v.items()}
                          for k, v in sahi_eval['per_class'].items()},
            'total_time': float(sahi_time),
        },
        'wssai': {
            'mAP@0.5': float(wssai_eval['mAP@0.5']),
            'mean_Precision': float(wssai_eval['mean_Precision']),
            'mean_Recall': float(wssai_eval['mean_Recall']),
            'per_class': {k: {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv
                              for kk, vv in v.items()}
                          for k, v in wssai_eval['per_class'].items()},
            'total_time': float(wssai_time),
        },
        'conf_sweep': {
            str(k): {
                'mAP@0.5': float(v['mAP@0.5']),
                'mean_Recall': float(v['mean_Recall']),
            } for k, v in conf_results_dict.items()
        },
        'config': {
            'slice_size': SLICE_SIZE,
            'overlap_ratio': OVERLAP_RATIO,
            'conf_threshold': CONF_THRESHOLD,
            'iou_threshold': IOU_THRESHOLD,
            'imgsz': IMGSZ,
        },
    }

    if large_map50 is not None:
        result_json['large_imgsz'] = {
            'mAP@0.5': float(large_map50),
            'mean_Recall': float(large_mr),
        }

    json_path = output_dir / 'wssai_eval_results.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result_json, f, ensure_ascii=False, indent=2)
    print(f"\n[INFO] 结果已保存到: {json_path}")

    # ============================================================
    # 10. 结论
    # ============================================================
    print("\n" + "=" * 70)
    print("10. 结论")
    print("=" * 70)

    best_method = "标准推理"
    best_map = s_map
    best_recall = s_mr

    if h_map > best_map:
        best_method = "SAHI切片推理"
        best_map = h_map
        best_recall = h_mr

    if w_map > best_map:
        best_method = "WSSAI水域感知切片推理"
        best_map = w_map
        best_recall = w_mr

    # 检查低阈值推理
    best_conf_map = 0
    best_conf = 0.25
    for conf_val, conf_eval in conf_results_dict.items():
        if conf_eval['mAP@0.5'] > best_conf_map:
            best_conf_map = conf_eval['mAP@0.5']
            best_conf = conf_val

    print(f"  最佳mAP方法: {best_method} (mAP50={best_map:.4f}, Recall={best_recall:.4f})")
    print(f"  最佳置信度阈值: conf={best_conf:.2f} (mAP50={best_conf_map:.4f})")

    if sahi_recall_delta > 0.05:
        print(f"\n  ✅ SAHI切片推理显著提升Recall (+{sahi_recall_delta:.4f})")
        print(f"     建议将SAHI/WSSAI作为核心创新点")
    elif sahi_recall_delta > 0.02:
        print(f"\n  ⚠️ SAHI切片推理小幅提升Recall (+{sahi_recall_delta:.4f})")
        print(f"     可作为辅助创新点，但提升有限")
    else:
        print(f"\n  ❌ SAHI切片推理未显著提升Recall ({sahi_recall_delta:+.4f})")
        print(f"     需要考虑其他创新方向")

    print("\n" + "=" * 70)
    print("WSSAI评估完成！")
    print("=" * 70)