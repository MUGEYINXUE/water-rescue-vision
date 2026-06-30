"""
SAHI切片推理评估 - 对比标准推理和切片推理的效果

核心思路：
    SAHI（Slicing Aided Hyper Inference）将大图切成小块分别检测，再合并结果。
    对小目标检测非常有效，特别是person和wood这类在图像中占比很小的目标。

评估流程：
    1. 标准推理：直接用YOLO对整图推理
    2. SAHI切片推理：将图像切成小块推理后合并
    3. 对比两种方式的Recall/mAP提升

使用方法：
    python benchmark_sahi.py
    python benchmark_sahi.py --conf 0.15
    python benchmark_sahi.py --slice-size 320 --overlap 0.25
"""

import sys
import os
import time
import multiprocessing
import warnings
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional

warnings.filterwarnings('ignore')
os.environ['YOLO_VERBOSE'] = 'False'

if __name__ == '__main__':
    multiprocessing.freeze_support()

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

    # 注册自定义模块
    sys.path.insert(0, str(PROJECT_ROOT))
    from models.detector.ultralytics_custom_modules import register_custom_modules
    register_custom_modules()

    import numpy as np
    import cv2
    import torch
    from ultralytics import YOLO

    # ============================================================
    # 参数配置
    # ============================================================
    CONF_THRESHOLD = 0.25       # 置信度阈值
    SLICE_SIZE = 320            # 切片大小
    OVERLAP_RATIO = 0.2         # 切片重叠比例
    IOU_THRESHOLD = 0.5         # mAP评估IoU阈值
    NMS_IOU = 0.45              # 合并后NMS的IoU阈值
    MAX_DET = 300               # 最大检测数

    # 类别名称
    CLASS_NAMES = ['person', 'boat', 'surfboard', 'wood', 'life_buoy']
    NUM_CLASSES = 5

    print(f"[INFO] 模型路径: {MODEL_PATH}")
    print(f"[INFO] 验证集图像目录: {VAL_IMG_DIR}")
    print(f"[INFO] 置信度阈值: {CONF_THRESHOLD}")
    print(f"[INFO] 切片大小: {SLICE_SIZE}")
    print(f"[INFO] 重叠比例: {OVERLAP_RATIO}")

    # 检查CUDA
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[INFO] 使用设备: {device}")
    if device == 'cuda':
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[INFO] GPU显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # ============================================================
    # 手动实现SAHI切片推理（无需安装sahi库）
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
        """手动切片推理

        将大图切成小块分别推理，再将局部坐标转换为全局坐标，
        最后通过NMS去重合并。

        Args:
            model: YOLO模型
            image: 输入图像 (H, W, 3) BGR格式
            slice_size: 切片大小
            overlap: 重叠比例
            conf: 置信度阈值
            iou: NMS IoU阈值
            imgsz: 推理时输入尺寸

        Returns:
            检测结果列表 [{'bbox': [x1,y1,x2,y2], 'conf': float, 'cls': int}, ...]
        """
        h, w = image.shape[:2]
        stride = int(slice_size * (1 - overlap))
        if stride <= 0:
            stride = slice_size // 2

        all_detections = []

        # 遍历切片
        for y_start in range(0, h, stride):
            for x_start in range(0, w, stride):
                y_end = min(y_start + slice_size, h)
                x_end = min(x_start + slice_size, w)

                # 边界切片可能太小，跳过
                crop_h = y_end - y_start
                crop_w = x_end - x_start
                if crop_h < slice_size // 2 or crop_w < slice_size // 2:
                    continue

                # 裁剪
                crop = image[y_start:y_end, x_start:x_end]

                # 推理
                results = model.predict(crop, verbose=False, imgsz=imgsz, conf=conf, iou=iou)

                for r in results:
                    if r.boxes is None or len(r.boxes) == 0:
                        continue
                    for box in r.boxes:
                        x1, y1, bx2, by2 = box.xyxy[0].cpu().numpy()
                        confidence = float(box.conf[0].cpu().numpy())
                        cls_id = int(box.cls[0].cpu().numpy())

                        # 局部坐标 -> 全局坐标
                        global_x1 = x1 + x_start
                        global_y1 = y1 + y_start
                        global_x2 = bx2 + x_start
                        global_y2 = by2 + y_start

                        # 裁剪到图像范围
                        global_x1 = max(0, min(global_x1, w))
                        global_y1 = max(0, min(global_y1, h))
                        global_x2 = max(0, min(global_x2, w))
                        global_y2 = max(0, min(global_y2, h))

                        # 检查框的有效性
                        bw = global_x2 - global_x1
                        bh = global_y2 - global_y1
                        if bw < 2 or bh < 2:
                            continue

                        all_detections.append({
                            'bbox': [float(global_x1), float(global_y1),
                                     float(global_x2), float(global_y2)],
                            'conf': confidence,
                            'cls': cls_id,
                        })

        # NMS去重
        if len(all_detections) > 0:
            all_detections = nms_detections(all_detections, iou_threshold=iou)

        return all_detections

    def nms_detections(
        detections: List[Dict],
        iou_threshold: float = 0.45,
    ) -> List[Dict]:
        """对检测结果执行NMS

        Args:
            detections: 检测结果列表
            iou_threshold: NMS IoU阈值

        Returns:
            NMS后的检测结果列表
        """
        if len(detections) == 0:
            return []

        # 按类别分组执行NMS
        result = []
        for cls_id in range(NUM_CLASSES):
            cls_dets = [d for d in detections if d['cls'] == cls_id]
            if len(cls_dets) == 0:
                continue

            # 按置信度排序
            cls_dets.sort(key=lambda x: x['conf'], reverse=True)

            boxes = np.array([d['bbox'] for d in cls_dets])
            scores = np.array([d['conf'] for d in cls_dets])

            # 计算面积
            x1 = boxes[:, 0]
            y1 = boxes[:, 1]
            x2 = boxes[:, 2]
            y2 = boxes[:, 3]
            areas = (x2 - x1) * (y2 - y1)

            keep = []
            order = scores.argsort()[::-1]

            while order.size > 0:
                i = order[0]
                keep.append(i)

                if order.size == 1:
                    break

                # 计算IoU
                xx1 = np.maximum(x1[i], x1[order[1:]])
                yy1 = np.maximum(y1[i], y1[order[1:]])
                xx2 = np.minimum(x2[i], x2[order[1:]])
                yy2 = np.minimum(y2[i], y2[order[1:]])

                inter_w = np.maximum(0, xx2 - xx1)
                inter_h = np.maximum(0, yy2 - yy1)
                inter_area = inter_w * inter_h

                iou = inter_area / (areas[i] + areas[order[1:]] - inter_area + 1e-6)

                # 保留IoU小于阈值的
                inds = np.where(iou <= iou_threshold)[0]
                order = order[inds + 1]

            result.extend([cls_dets[i] for i in keep])

        return result

    # ============================================================
    # YOLO格式标注读取
    # ============================================================
    def read_yolo_labels(label_path: Path, img_w: int, img_h: int) -> List[Dict]:
        """读取YOLO格式的标注文件

        Args:
            label_path: 标注文件路径
            img_w: 图像宽度
            img_h: 图像高度

        Returns:
            标注列表 [{'bbox': [x1,y1,x2,y2], 'cls': int}, ...]
        """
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

                labels.append({
                    'bbox': [x1, y1, x2, y2],
                    'cls': cls_id,
                })

        return labels

    # ============================================================
    # mAP计算
    # ============================================================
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
        ap = 0.0
        for t in np.arange(0, 1.1, 0.1):
            mask = recall >= t
            if mask.any():
                ap += np.max(precision[mask]) / 11.0
        return ap

    def evaluate_detections(
        all_predictions: Dict[str, List[Dict]],
        all_ground_truths: Dict[str, List[Dict]],
        iou_threshold: float = 0.5,
    ) -> Dict:
        """评估检测结果

        Args:
            all_predictions: 图像名 -> 预测列表
            all_ground_truths: 图像名 -> 真值列表
            iou_threshold: IoU阈值

        Returns:
            评估结果字典
        """
        # 按类别收集所有预测和真值
        class_results = {}

        for cls_id in range(NUM_CLASSES):
            cls_name = CLASS_NAMES[cls_id]

            # 收集所有图像中该类别的预测和真值
            all_preds = []
            all_gts = []
            num_gt = 0

            for img_name in all_ground_truths:
                gts = [g for g in all_ground_truths[img_name] if g['cls'] == cls_id]
                preds = [p for p in all_predictions.get(img_name, []) if p['cls'] == cls_id]

                num_gt += len(gts)

                for pred in preds:
                    all_preds.append({
                        'bbox': pred['bbox'],
                        'conf': pred['conf'],
                        'img_name': img_name,
                        'matched': False,
                    })

                for gt in gts:
                    all_gts.append({
                        'bbox': gt['bbox'],
                        'img_name': img_name,
                        'matched': False,
                    })

            # 按置信度排序预测
            all_preds.sort(key=lambda x: x['conf'], reverse=True)

            # 计算TP/FP
            tp = np.zeros(len(all_preds))
            fp = np.zeros(len(all_preds))

            for pred_idx, pred in enumerate(all_preds):
                # 在同一图像中寻找最佳匹配的真值
                best_iou = 0.0
                best_gt_idx = -1

                for gt_idx, gt in enumerate(all_gts):
                    if gt['img_name'] != pred['img_name']:
                        continue
                    if gt['matched']:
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

            # 计算Precision/Recall
            cum_tp = np.cumsum(tp)
            cum_fp = np.cumsum(fp)
            precision = cum_tp / (cum_tp + cum_fp + 1e-6)
            recall = cum_tp / (num_gt + 1e-6)

            # 计算AP
            ap = compute_ap(recall.tolist(), precision.tolist()) if num_gt > 0 else 0.0

            # 最终P/R
            final_precision = float(precision[-1]) if len(precision) > 0 else 0.0
            final_recall = float(recall[-1]) if len(recall) > 0 and num_gt > 0 else 0.0

            class_results[cls_name] = {
                'AP': ap,
                'Precision': final_precision,
                'Recall': final_recall,
                'num_gt': num_gt,
                'num_pred': len(all_preds),
                'num_tp': int(cum_tp[-1]) if len(cum_tp) > 0 else 0,
            }

        # 计算mAP
        mAP = np.mean([r['AP'] for r in class_results.values()])
        mean_precision = np.mean([r['Precision'] for r in class_results.values()])
        mean_recall = np.mean([r['Recall'] for r in class_results.values()])

        return {
            'mAP@0.5': mAP,
            'mean_Precision': mean_precision,
            'mean_Recall': mean_recall,
            'per_class': class_results,
        }

    # ============================================================
    # 主评估流程
    # ============================================================
    print("\n" + "=" * 70)
    print("SAHI切片推理评估 - 对比标准推理 vs 切片推理")
    print("=" * 70)

    # 加载模型
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] 模型文件不存在: {MODEL_PATH}")
        sys.exit(1)

    model = YOLO(MODEL_PATH)

    # 收集验证集图像
    img_extensions = ('.PNG', '.png', '.jpg', '.jpeg', '.bmp')
    val_images = []
    for ext in img_extensions:
        val_images.extend(sorted(VAL_IMG_DIR.glob(f'*{ext}')))

    print(f"[INFO] 验证集图像数量: {len(val_images)}")

    if len(val_images) == 0:
        print("[ERROR] 未找到验证集图像")
        sys.exit(1)

    # ---- 标准推理 ----
    print("\n" + "-" * 50)
    print("1. 标准推理 (imgsz=640, conf={})".format(CONF_THRESHOLD))
    print("-" * 50)

    standard_predictions = {}
    standard_time = 0.0

    for idx, img_path in enumerate(val_images):
        img_name = img_path.stem

        # 读取图像
        try:
            buf = np.fromfile(str(img_path), dtype=np.uint8)
            image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        except Exception:
            image = cv2.imread(str(img_path))

        if image is None:
            continue

        img_h, img_w = image.shape[:2]

        # 标准推理
        t0 = time.time()
        results = model.predict(image, verbose=False, imgsz=640, conf=CONF_THRESHOLD, iou=NMS_IOU)
        standard_time += time.time() - t0

        dets = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                dets.append({
                    'bbox': [float(x1), float(y1), float(x2), float(y2)],
                    'conf': conf,
                    'cls': cls_id,
                })

        standard_predictions[img_name] = dets

        if (idx + 1) % 20 == 0 or (idx + 1) == len(val_images):
            print(f"  进度: [{idx+1}/{len(val_images)}] {img_name}: {len(dets)}个检测")

    print(f"  标准推理总耗时: {standard_time:.2f}s, 平均: {standard_time/len(val_images):.3f}s/图")

    # ---- SAHI切片推理 ----
    print("\n" + "-" * 50)
    print(f"2. SAHI切片推理 (slice_size={SLICE_SIZE}, overlap={OVERLAP_RATIO}, conf={CONF_THRESHOLD})")
    print("-" * 50)

    sahi_predictions = {}
    sahi_time = 0.0

    for idx, img_path in enumerate(val_images):
        img_name = img_path.stem

        # 读取图像
        try:
            buf = np.fromfile(str(img_path), dtype=np.uint8)
            image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        except Exception:
            image = cv2.imread(str(img_path))

        if image is None:
            continue

        # SAHI切片推理
        t0 = time.time()
        dets = sliced_predict(
            model, image,
            slice_size=SLICE_SIZE,
            overlap=OVERLAP_RATIO,
            conf=CONF_THRESHOLD,
            iou=NMS_IOU,
            imgsz=640,
        )
        sahi_time += time.time() - t0

        sahi_predictions[img_name] = dets

        if (idx + 1) % 20 == 0 or (idx + 1) == len(val_images):
            print(f"  进度: [{idx+1}/{len(val_images)}] {img_name}: {len(dets)}个检测")

    print(f"  SAHI推理总耗时: {sahi_time:.2f}s, 平均: {sahi_time/len(val_images):.3f}s/图")

    # ---- 读取真值 ----
    print("\n" + "-" * 50)
    print("3. 读取验证集真值标注")
    print("-" * 50)

    ground_truths = {}
    total_gt_per_class = {name: 0 for name in CLASS_NAMES}

    for img_path in val_images:
        img_name = img_path.stem
        label_path = VAL_LBL_DIR / (img_name + '.txt')

        # 读取图像获取尺寸
        try:
            buf = np.fromfile(str(img_path), dtype=np.uint8)
            image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        except Exception:
            image = cv2.imread(str(img_path))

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

    # ---- 评估 ----
    print("\n" + "-" * 50)
    print("4. 评估结果对比")
    print("-" * 50)

    # 标准推理评估
    standard_results = evaluate_detections(standard_predictions, ground_truths, IOU_THRESHOLD)

    # SAHI推理评估
    sahi_results = evaluate_detections(sahi_predictions, ground_truths, IOU_THRESHOLD)

    # 打印对比表
    print(f"\n{'=' * 80}")
    print(f"  评估结果对比 - 标准推理 vs SAHI切片推理")
    print(f"{'=' * 80}")
    print(f"  {'类别':<12} {'标准AP@0.5':>12} {'SAHI AP@0.5':>12} {'标准Recall':>12} {'SAHI Recall':>12} {'提升':>8}")
    print(f"  {'-' * 70}")

    for cls_name in CLASS_NAMES:
        s_ap = standard_results['per_class'][cls_name]['AP']
        h_ap = sahi_results['per_class'][cls_name]['AP']
        s_r = standard_results['per_class'][cls_name]['Recall']
        h_r = sahi_results['per_class'][cls_name]['Recall']
        delta = h_ap - s_ap
        delta_str = f"+{delta:.3f}" if delta > 0 else f"{delta:.3f}"

        print(f"  {cls_name:<12} {s_ap:>12.4f} {h_ap:>12.4f} {s_r:>12.4f} {h_r:>12.4f} {delta_str:>8}")

    print(f"  {'-' * 70}")
    s_map = standard_results['mAP@0.5']
    h_map = sahi_results['mAP@0.5']
    s_mr = standard_results['mean_Recall']
    h_mr = sahi_results['mean_Recall']
    delta_map = h_map - s_map
    delta_str = f"+{delta_map:.3f}" if delta_map > 0 else f"{delta_map:.3f}"

    print(f"  {'mAP@0.5':<12} {s_map:>12.4f} {h_map:>12.4f} {s_mr:>12.4f} {h_mr:>12.4f} {delta_str:>8}")
    print(f"{'=' * 80}")

    # ---- 检测数量对比 ----
    print(f"\n  检测数量对比:")
    print(f"  {'类别':<12} {'真值':>8} {'标准检测':>10} {'SAHI检测':>10} {'标准TP':>8} {'SAHI TP':>8}")
    print(f"  {'-' * 60}")

    for cls_name in CLASS_NAMES:
        num_gt = standard_results['per_class'][cls_name]['num_gt']
        s_pred = standard_results['per_class'][cls_name]['num_pred']
        h_pred = sahi_results['per_class'][cls_name]['num_pred']
        s_tp = standard_results['per_class'][cls_name]['num_tp']
        h_tp = sahi_results['per_class'][cls_name]['num_tp']

        print(f"  {cls_name:<12} {num_gt:>8} {s_pred:>10} {h_pred:>10} {s_tp:>8} {h_tp:>8}")

    # ---- 速度对比 ----
    print(f"\n  速度对比:")
    print(f"  标准推理: {standard_time:.2f}s ({len(val_images)/standard_time:.1f} FPS)")
    print(f"  SAHI推理: {sahi_time:.2f}s ({len(val_images)/sahi_time:.1f} FPS)")
    print(f"  速度比: {sahi_time/standard_time:.2f}x")

    # ---- 保存结果 ----
    output_dir = PROJECT_ROOT / 'runs' / 'sahi_eval'
    output_dir.mkdir(parents=True, exist_ok=True)

    result_json = {
        'standard': {
            'mAP@0.5': float(standard_results['mAP@0.5']),
            'mean_Precision': float(standard_results['mean_Precision']),
            'mean_Recall': float(standard_results['mean_Recall']),
            'per_class': {k: {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv
                              for kk, vv in v.items()}
                          for k, v in standard_results['per_class'].items()},
            'total_time': float(standard_time),
        },
        'sahi': {
            'mAP@0.5': float(sahi_results['mAP@0.5']),
            'mean_Precision': float(sahi_results['mean_Precision']),
            'mean_Recall': float(sahi_results['mean_Recall']),
            'per_class': {k: {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv
                              for kk, vv in v.items()}
                          for k, v in sahi_results['per_class'].items()},
            'total_time': float(sahi_time),
        },
        'config': {
            'slice_size': SLICE_SIZE,
            'overlap_ratio': OVERLAP_RATIO,
            'conf_threshold': CONF_THRESHOLD,
            'iou_threshold': IOU_THRESHOLD,
        },
    }

    json_path = output_dir / 'sahi_eval_results.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result_json, f, ensure_ascii=False, indent=2)
    print(f"\n[INFO] 结果已保存到: {json_path}")

    # ============================================================
    # 降低conf阈值评估
    # ============================================================
    print("\n" + "=" * 70)
    print("5. 不同置信度阈值的Recall对比（标准推理）")
    print("=" * 70)

    for conf_val in [0.25, 0.20, 0.15, 0.10]:
        conf_predictions = {}
        for img_path in val_images:
            img_name = img_path.stem
            try:
                buf = np.fromfile(str(img_path), dtype=np.uint8)
                image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            except Exception:
                image = cv2.imread(str(img_path))

            if image is None:
                continue

            results = model.predict(image, verbose=False, imgsz=640, conf=conf_val, iou=NMS_IOU)
            dets = []
            for r in results:
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    cls_id = int(box.cls[0].cpu().numpy())
                    dets.append({
                        'bbox': [float(x1), float(y1), float(x2), float(y2)],
                        'conf': conf,
                        'cls': cls_id,
                    })
            conf_predictions[img_name] = dets

        conf_results = evaluate_detections(conf_predictions, ground_truths, IOU_THRESHOLD)

        # 打印各类别Recall
        person_recall = conf_results['per_class']['person']['Recall']
        wood_recall = conf_results['per_class']['wood']['Recall']
        print(f"  conf={conf_val:.2f}: mAP={conf_results['mAP@0.5']:.4f}, "
              f"person_R={person_recall:.4f}, wood_R={wood_recall:.4f}, "
              f"mean_R={conf_results['mean_Recall']:.4f}")

    print("\n" + "=" * 70)
    print("SAHI评估完成！")
    print("=" * 70)