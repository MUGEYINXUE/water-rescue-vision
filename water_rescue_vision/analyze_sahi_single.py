"""分析SAHI切片推理在单张图片上的效果"""
import sys, os, multiprocessing, warnings, time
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

    MODEL_PATH = str(PROJECT_ROOT / 'runs' / 'ultralytics' / 'loop_r2_yolo11n_cbam_fixed' / 'weights' / 'best.pt')

    spec = importlib.util.spec_from_file_location(
        'ultralytics_custom_modules',
        str(PROJECT_ROOT / 'models' / 'detector' / 'ultralytics_custom_modules.py')
    )
    custom_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(custom_mod)
    custom_mod.register_custom_modules()

    model = YOLO(MODEL_PATH)

    img_extensions = ('.PNG', '.png', '.jpg', '.jpeg', '.bmp')
    val_images = []
    for ext in img_extensions:
        val_images.extend(sorted(VAL_IMG_DIR.glob(f'*{ext}')))

    # 选一张有大量检测的图片
    test_img_path = None
    for p in val_images:
        if '0014_50m_3_000005' in p.name:
            test_img_path = p
            break

    if test_img_path is None:
        print('未找到测试图片')
        sys.exit(1)

    print(f'测试图片: {test_img_path.name}')

    try:
        buf = np.fromfile(str(test_img_path), dtype=np.uint8)
        image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        image = cv2.imread(str(test_img_path))

    h, w = image.shape[:2]
    print(f'图像尺寸: {w}x{h}')

    CLASS_NAMES = ['person', 'boat', 'surfboard', 'wood', 'life_buoy']

    # 标准推理
    results = model.predict(image, verbose=False, imgsz=640, conf=0.25, iou=0.45)
    std_dets = []
    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())
            cls_id = int(box.cls[0].cpu().numpy())
            std_dets.append({'bbox': [float(x1), float(y1), float(x2), float(y2)], 'conf': conf, 'cls': cls_id})

    print(f'\n标准推理: {len(std_dets)}个检测')
    for d in std_dets:
        bw = d['bbox'][2] - d['bbox'][0]
        bh = d['bbox'][3] - d['bbox'][1]
        print(f'  {CLASS_NAMES[d["cls"]]:<12} conf={d["conf"]:.3f} size={bw:.0f}x{bh:.0f}')

    # SAHI切片推理 - 不同参数
    for slice_size in [320, 480, 640]:
        for overlap in [0.1, 0.2]:
            stride = int(slice_size * (1 - overlap))
            all_dets = []
            n_slices = 0
            for y_start in range(0, h, stride):
                for x_start in range(0, w, stride):
                    y_end = min(y_start + slice_size, h)
                    x_end = min(x_start + slice_size, w)
                    crop_h = y_end - y_start
                    crop_w = x_end - x_start
                    if crop_h < slice_size // 2 or crop_w < slice_size // 2:
                        continue
                    n_slices += 1
                    crop = image[y_start:y_end, x_start:x_end]
                    results = model.predict(crop, verbose=False, imgsz=640, conf=0.25, iou=0.45)
                    for r in results:
                        if r.boxes is None:
                            continue
                        for box in r.boxes:
                            bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy()
                            confidence = float(box.conf[0].cpu().numpy())
                            cls_id = int(box.cls[0].cpu().numpy())
                            gx1 = max(0, min(float(bx1 + x_start), w))
                            gy1 = max(0, min(float(by1 + y_start), h))
                            gx2 = max(0, min(float(bx2 + x_start), w))
                            gy2 = max(0, min(float(by2 + y_start), h))
                            all_dets.append({'bbox': [gx1, gy1, gx2, gy2], 'conf': confidence, 'cls': cls_id})

            print(f'\nSAHI slice={slice_size} overlap={overlap}: {n_slices}个切片, {len(all_dets)}个检测(合并前)')

            cls_counts = {}
            for d in all_dets:
                n = CLASS_NAMES[d['cls']]
                cls_counts[n] = cls_counts.get(n, 0) + 1
            for n, c in sorted(cls_counts.items()):
                print(f'  {n}: {c}')

    # 大图推理
    print(f'\n大图推理 (imgsz=1280):')
    results = model.predict(image, verbose=False, imgsz=1280, conf=0.25, iou=0.45)
    large_dets = []
    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())
            cls_id = int(box.cls[0].cpu().numpy())
            large_dets.append({'bbox': [float(x1), float(y1), float(x2), float(y2)], 'conf': conf, 'cls': cls_id})

    print(f'  {len(large_dets)}个检测')
    for d in large_dets:
        bw = d['bbox'][2] - d['bbox'][0]
        bh = d['bbox'][3] - d['bbox'][1]
        print(f'  {CLASS_NAMES[d["cls"]]:<12} conf={d["conf"]:.3f} size={bw:.0f}x{bh:.0f}')