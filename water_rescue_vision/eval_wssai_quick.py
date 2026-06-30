"""
WSSAI快速评估 - 采样200张图片，对比关键推理策略

重点对比：
1. 标准推理 (imgsz=640, conf=0.25)
2. 大图推理 (imgsz=1280, conf=0.25)
3. SAHI切片推理 (slice=640, overlap=0.2)
4. 降低置信度推理 (conf=0.15)
"""
import sys, os, multiprocessing, warnings, time, json
warnings.filterwarnings('ignore')
os.environ['YOLO_VERBOSE'] = 'False'

if __name__ == '__main__':
    multiprocessing.freeze_support()

    from pathlib import Path
    import numpy as np
    import cv2
    import torch
    from ultralytics import YOLO
    import importlib.util

    PROJECT_ROOT = Path(r'D:/0硕士/研1/2025_2026/智能建造大赛/project/water_rescue_vision')
    DATABASE_ROOT = Path(r'D:/0硕士/研1/2025_2026/智能建造大赛/project/database')
    VAL_IMG_DIR = DATABASE_ROOT / 'mobdrone_yolo_enhanced' / 'images' / 'val'
    VAL_LBL_DIR = DATABASE_ROOT / 'mobdrone_yolo_enhanced' / 'labels' / 'val'

    MODEL_PATH = str(PROJECT_ROOT / 'runs' / 'ultralytics' / 'loop_r2_yolo11n_cbam_fixed' / 'weights' / 'best.pt')

    spec = importlib.util.spec_from_file_location(
        'ultralytics_custom_modules',
        str(PROJECT_ROOT / 'models' / 'detector' / 'ultralytics_custom_modules.py')
    )
    custom_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(custom_mod)
    custom_mod.register_custom_modules()

    model = YOLO(MODEL_PATH)

    CLASS_NAMES = ['person', 'boat', 'surfboard', 'wood', 'life_buoy']
    NUM_CLASSES = 5

    # 收集验证集图像
    img_extensions = ('.PNG', '.png', '.jpg', '.jpeg', '.bmp')
    val_images = []
    for ext in img_extensions:
        val_images.extend(sorted(VAL_IMG_DIR.glob(f'*{ext}')))
    val_images = sorted(set(val_images))

    # 采样200张
    SAMPLE_SIZE = 200
    np.random.seed(42)
    indices = sorted(np.random.choice(len(val_images), SAMPLE_SIZE, replace=False))
    val_images = [val_images[i] for i in indices]

    print(f'采样评估: {len(val_images)}张图片')

    # 工具函数
    def read_image(img_path):
        try:
            buf = np.fromfile(str(img_path), dtype=np.uint8)
            return cv2.imdecode(buf, cv2.IMREAD_COLOR)
        except Exception:
            return cv2.imread(str(img_path))

    def read_yolo_labels(label_path, img_w, img_h):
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
                labels.append({'bbox': [cx-w/2, cy-h/2, cx+w/2, cy+h/2], 'cls': cls_id})
        return labels

    def compute_iou(box1, box2):
        x1 = max(box1[0], box2[0]); y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2]); y2 = min(box1[3], box2[3])
        inter = max(0, x2-x1) * max(0, y2-y1)
        area1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
        area2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
        return inter / (area1 + area2 - inter + 1e-6)

    def compute_ap(recall, precision):
        recall = np.array(recall)
        precision = np.array(precision)
        ap = 0.0
        for t in np.arange(0, 1.1, 0.1):
            mask = recall >= t
            if np.any(mask):
                ap += np.max(precision[mask]) / 11.0
        return ap

    def nms_detections(detections, iou_threshold=0.45):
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
            x1 = boxes[:, 0]; y1 = boxes[:, 1]; x2 = boxes[:, 2]; y2 = boxes[:, 3]
            areas = (x2-x1) * (y2-y1)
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
                inter_w = np.maximum(0, xx2-xx1)
                inter_h = np.maximum(0, yy2-yy1)
                inter_area = inter_w * inter_h
                iou = inter_area / (areas[i] + areas[order[1:]] - inter_area + 1e-6)
                inds = np.where(iou <= iou_threshold)[0]
                order = order[inds + 1]
            result.extend([cls_dets[i] for i in keep])
        return result

    def evaluate_detections(all_predictions, all_ground_truths, iou_threshold=0.5):
        class_results = {}
        for cls_id in range(NUM_CLASSES):
            cls_name = CLASS_NAMES[cls_id]
            all_preds = []; all_gts = []; num_gt = 0
            for img_name in all_ground_truths:
                gts = [g for g in all_ground_truths[img_name] if g['cls'] == cls_id]
                preds = [p for p in all_predictions.get(img_name, []) if p['cls'] == cls_id]
                num_gt += len(gts)
                for pred in preds:
                    all_preds.append({'bbox': pred['bbox'], 'conf': pred['conf'], 'img_name': img_name, 'matched': False})
                for gt in gts:
                    all_gts.append({'bbox': gt['bbox'], 'img_name': img_name, 'matched': False})
            all_preds.sort(key=lambda x: x['conf'], reverse=True)
            tp = np.zeros(len(all_preds)); fp = np.zeros(len(all_preds))
            for pred_idx, pred in enumerate(all_preds):
                best_iou = 0.0; best_gt_idx = -1
                for gt_idx, gt in enumerate(all_gts):
                    if gt['img_name'] != pred['img_name'] or gt['matched']:
                        continue
                    iou = compute_iou(pred['bbox'], gt['bbox'])
                    if iou > best_iou:
                        best_iou = iou; best_gt_idx = gt_idx
                if best_iou >= iou_threshold and best_gt_idx >= 0:
                    tp[pred_idx] = 1; all_gts[best_gt_idx]['matched'] = True
                else:
                    fp[pred_idx] = 1
            cum_tp = np.cumsum(tp); cum_fp = np.cumsum(fp)
            precision = cum_tp / (cum_tp + cum_fp + 1e-6)
            recall = cum_tp / (num_gt + 1e-6)
            ap = compute_ap(recall.tolist(), precision.tolist()) if num_gt > 0 else 0.0
            class_results[cls_name] = {
                'AP': ap,
                'Precision': float(precision[-1]) if len(precision) > 0 else 0.0,
                'Recall': float(recall[-1]) if len(recall) > 0 and num_gt > 0 else 0.0,
                'num_gt': num_gt, 'num_pred': len(all_preds),
                'num_tp': int(cum_tp[-1]) if len(cum_tp) > 0 else 0,
            }
        mAP = np.mean([r['AP'] for r in class_results.values()])
        mean_precision = np.mean([r['Precision'] for r in class_results.values()])
        mean_recall = np.mean([r['Recall'] for r in class_results.values()])
        return {'mAP@0.5': mAP, 'mean_Precision': mean_precision, 'mean_Recall': mean_recall, 'per_class': class_results}

    def predict_standard(model, image, imgsz=640, conf=0.25, iou=0.45):
        """标准推理"""
        results = model.predict(image, verbose=False, imgsz=imgsz, conf=conf, iou=iou)
        dets = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                c = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                dets.append({'bbox': [float(x1), float(y1), float(x2), float(y2)], 'conf': c, 'cls': cls_id})
        return dets

    def predict_sahi(model, image, slice_size=640, overlap=0.2, conf=0.25, iou=0.45, imgsz=640):
        """SAHI切片推理"""
        h, w = image.shape[:2]
        stride = int(slice_size * (1 - overlap))
        if stride <= 0:
            stride = slice_size // 2
        all_dets = []
        for y_start in range(0, h, stride):
            for x_start in range(0, w, stride):
                y_end = min(y_start + slice_size, h)
                x_end = min(x_start + slice_size, w)
                crop_h = y_end - y_start; crop_w = x_end - x_start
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
                        gx1 = max(0, min(float(bx1 + x_start), w))
                        gy1 = max(0, min(float(by1 + y_start), h))
                        gx2 = max(0, min(float(bx2 + x_start), w))
                        gy2 = max(0, min(float(by2 + y_start), h))
                        bw = gx2 - gx1; bh = gy2 - gy1
                        if bw < 2 or bh < 2:
                            continue
                        all_dets.append({'bbox': [gx1, gy1, gx2, gy2], 'conf': confidence, 'cls': cls_id})
        if len(all_dets) > 0:
            all_dets = nms_detections(all_dets, iou_threshold=iou)
        return all_dets

    # 读取真值
    print('读取真值标注...')
    ground_truths = {}
    for img_path in val_images:
        img_name = img_path.stem
        label_path = VAL_LBL_DIR / (img_name + '.txt')
        image = read_image(img_path)
        if image is None:
            continue
        img_h, img_w = image.shape[:2]
        ground_truths[img_name] = read_yolo_labels(label_path, img_w, img_h)

    total_gt = {name: 0 for name in CLASS_NAMES}
    for labels in ground_truths.values():
        for l in labels:
            total_gt[CLASS_NAMES[l['cls']]] += 1
    print(f'真值: {total_gt}')

    # 1. 标准推理 (imgsz=640, conf=0.25)
    print('\n1. 标准推理 (imgsz=640, conf=0.25)')
    std_preds = {}; std_time = 0
    for idx, img_path in enumerate(val_images):
        img_name = img_path.stem
        image = read_image(img_path)
        if image is None:
            continue
        t0 = time.time()
        std_preds[img_name] = predict_standard(model, image, imgsz=640, conf=0.25)
        std_time += time.time() - t0
        if (idx+1) % 50 == 0:
            print(f'  [{idx+1}/{len(val_images)}]')
    std_eval = evaluate_detections(std_preds, ground_truths)
    print(f'  mAP50={std_eval["mAP@0.5"]:.4f} Recall={std_eval["mean_Recall"]:.4f} time={std_time:.1f}s')

    # 2. 大图推理 (imgsz=1280, conf=0.25)
    print('\n2. 大图推理 (imgsz=1280, conf=0.25)')
    large_preds = {}; large_time = 0
    for idx, img_path in enumerate(val_images):
        img_name = img_path.stem
        image = read_image(img_path)
        if image is None:
            continue
        t0 = time.time()
        large_preds[img_name] = predict_standard(model, image, imgsz=1280, conf=0.25)
        large_time += time.time() - t0
        if (idx+1) % 50 == 0:
            print(f'  [{idx+1}/{len(val_images)}]')
    large_eval = evaluate_detections(large_preds, ground_truths)
    print(f'  mAP50={large_eval["mAP@0.5"]:.4f} Recall={large_eval["mean_Recall"]:.4f} time={large_time:.1f}s')

    # 3. 降低置信度推理 (imgsz=640, conf=0.15)
    print('\n3. 降低置信度推理 (imgsz=640, conf=0.15)')
    low_preds = {}; low_time = 0
    for idx, img_path in enumerate(val_images):
        img_name = img_path.stem
        image = read_image(img_path)
        if image is None:
            continue
        t0 = time.time()
        low_preds[img_name] = predict_standard(model, image, imgsz=640, conf=0.15)
        low_time += time.time() - t0
        if (idx+1) % 50 == 0:
            print(f'  [{idx+1}/{len(val_images)}]')
    low_eval = evaluate_detections(low_preds, ground_truths)
    print(f'  mAP50={low_eval["mAP@0.5"]:.4f} Recall={low_eval["mean_Recall"]:.4f} time={low_time:.1f}s')

    # 4. SAHI切片推理 (slice=640, overlap=0.2)
    print('\n4. SAHI切片推理 (slice=640, overlap=0.2, conf=0.25)')
    sahi_preds = {}; sahi_time = 0
    for idx, img_path in enumerate(val_images):
        img_name = img_path.stem
        image = read_image(img_path)
        if image is None:
            continue
        t0 = time.time()
        sahi_preds[img_name] = predict_sahi(model, image, slice_size=640, overlap=0.2, conf=0.25, imgsz=640)
        sahi_time += time.time() - t0
        if (idx+1) % 50 == 0:
            print(f'  [{idx+1}/{len(val_images)}]')
    sahi_eval = evaluate_detections(sahi_preds, ground_truths)
    print(f'  mAP50={sahi_eval["mAP@0.5"]:.4f} Recall={sahi_eval["mean_Recall"]:.4f} time={sahi_time:.1f}s')

    # 5. 大图+低conf (imgsz=1280, conf=0.15)
    print('\n5. 大图+低conf (imgsz=1280, conf=0.15)')
    large_low_preds = {}; large_low_time = 0
    for idx, img_path in enumerate(val_images):
        img_name = img_path.stem
        image = read_image(img_path)
        if image is None:
            continue
        t0 = time.time()
        large_low_preds[img_name] = predict_standard(model, image, imgsz=1280, conf=0.15)
        large_low_time += time.time() - t0
        if (idx+1) % 50 == 0:
            print(f'  [{idx+1}/{len(val_images)}]')
    large_low_eval = evaluate_detections(large_low_preds, ground_truths)
    print(f'  mAP50={large_low_eval["mAP@0.5"]:.4f} Recall={large_low_eval["mean_Recall"]:.4f} time={large_low_time:.1f}s')

    # 综合对比
    print('\n' + '=' * 90)
    print('  综合对比结果')
    print('=' * 90)
    methods = [
        ('标准推理(640,0.25)', std_eval, std_time),
        ('大图推理(1280,0.25)', large_eval, large_time),
        ('低conf推理(640,0.15)', low_eval, low_time),
        ('SAHI切片(640,0.2)', sahi_eval, sahi_time),
        ('大图+低conf(1280,0.15)', large_low_eval, large_low_time),
    ]

    print(f'  {"方法":<25} {"mAP50":>8} {"Recall":>8} {"P":>8} {"速度(FPS)":>10} {"mAP提升":>8} {"R提升":>8}')
    print(f'  {"-"*80}')
    for name, ev, t in methods:
        fps = len(val_images) / t if t > 0 else 0
        map_delta = ev['mAP@0.5'] - std_eval['mAP@0.5']
        r_delta = ev['mean_Recall'] - std_eval['mean_Recall']
        print(f'  {name:<25} {ev["mAP@0.5"]:>8.4f} {ev["mean_Recall"]:>8.4f} {ev["mean_Precision"]:>8.4f} {fps:>10.1f} {map_delta:>+8.4f} {r_delta:>+8.4f}')

    # 各类别详细对比
    print(f'\n  各类别Recall对比:')
    print(f'  {"类别":<12}', end='')
    for name, _, _ in methods:
        print(f' {name[:12]:>12}', end='')
    print()
    print(f'  {"-"*80}')
    for cls_name in CLASS_NAMES:
        print(f'  {cls_name:<12}', end='')
        for name, ev, _ in methods:
            r = ev['per_class'][cls_name]['Recall']
            print(f' {r:>12.4f}', end='')
        print()

    # 保存结果
    output_dir = PROJECT_ROOT / 'runs' / 'wssai_eval'
    output_dir.mkdir(parents=True, exist_ok=True)

    result_json = {}
    for name, ev, t in methods:
        key = name.replace(' ', '_').replace('(', '').replace(')', '').replace(',', '_')
        result_json[key] = {
            'mAP@0.5': float(ev['mAP@0.5']),
            'mean_Recall': float(ev['mean_Recall']),
            'mean_Precision': float(ev['mean_Precision']),
            'per_class': {k: {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv
                              for kk, vv in v.items()}
                          for k, v in ev['per_class'].items()},
            'total_time': float(t),
        }

    json_path = output_dir / 'wssai_quick_eval_results.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result_json, f, ensure_ascii=False, indent=2)
    print(f'\n结果已保存到: {json_path}')

    print('\n评估完成!')