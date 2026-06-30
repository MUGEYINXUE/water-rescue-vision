"""
优化循环第1轮：增强版数据集训练

使用增强版MOBDrone数据集（含surfboard/life_buoy训练样本）训练YOLOv11n+CBAM模型。

对比基准：
- 原始数据集 YOLOv11n Baseline: mAP@0.5 = 0.2176
- 原始数据集 YOLOv11n + CBAM:  mAP@0.5 = 0.2224

增强版数据集关键改进：
- surfboard: 0 → 1,931 (从无到有)
- life_buoy: 0 → 4,945 (从无到有)
- person: 2,153 → 15,565 (7x增强)
- boat: 654 → 9,120 (14x增强)
- wood: 223 → 2,811 (13x增强)
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO
from models.detector.ultralytics_custom_modules import register_custom_modules


def train_round1():
    """优化循环第1轮训练"""

    # 1. 注册自定义模块
    register_custom_modules()

    # 2. 从YAML创建模型
    model_yaml = PROJECT_ROOT / "configs" / "yolo11n_cbam.yaml"
    model = YOLO(str(model_yaml))

    # 3. 加载COCO预训练权重
    pretrained_path = PROJECT_ROOT.parent / "yolo11n.pt"
    if pretrained_path.exists():
        print(f"[INFO] 加载COCO预训练权重: {pretrained_path}")
        model.load(str(pretrained_path))
    else:
        print(f"[WARNING] 未找到COCO预训练权重: {pretrained_path}")

    # 4. 训练
    results = model.train(
        data=str(PROJECT_ROOT.parent / "database" / "mobdrone_yolo_enhanced" / "dataset.yaml"),
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        workers=8,
        project=str(PROJECT_ROOT / "runs" / "ultralytics"),
        name="loop_r1_cbam_enhanced",
        optimizer="AdamW",
        lr0=0.002,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=10,
        warmup_momentum=0.8,
        mosaic=1.0,
        mixup=0.15,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.9,
        fliplr=0.5,
        patience=30,  # 增大patience，数据量更大需要更多epoch收敛
        save_period=10,
        amp=True,
        exist_ok=True,
        verbose=True,
    )

    # 5. 验证
    metrics = model.val()

    print("\n" + "=" * 60)
    print("优化循环第1轮训练完成!")
    print("=" * 60)
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"各类别mAP@0.5: {metrics.box.map50_per_class}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")

    return results, metrics


if __name__ == "__main__":
    train_round1()