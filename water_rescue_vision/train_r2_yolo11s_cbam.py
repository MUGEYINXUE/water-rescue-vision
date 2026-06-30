"""
优化循环第2轮B：YOLOv11s + CBAM + 修复后数据集

使用YOLOv11s（更大模型）训练，参数量约9.4M（vs YOLOv11n的2.6M）。
更大模型有更强的特征提取能力，可能提升小目标（surfboard）的检测。
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO
from models.detector.ultralytics_custom_modules import register_custom_modules


def train_yolo11s_cbam():
    """第2轮训练B：YOLOv11s + CBAM + 修复后数据集"""
    register_custom_modules()

    # 从YAML创建模型（使用s scale）
    model_yaml = PROJECT_ROOT / "configs" / "yolo11s_cbam.yaml"
    model = YOLO(str(model_yaml))

    # 加载YOLOv11s预训练权重
    pretrained_path = PROJECT_ROOT.parent / "yolo11s.pt"
    if pretrained_path.exists():
        print(f"[INFO] 加载YOLOv11s预训练权重: {pretrained_path}")
        model.load(str(pretrained_path))
    else:
        print(f"[WARNING] 未找到YOLOv11s预训练权重: {pretrained_path}")
        print("[INFO] 将使用COCO预训练权重从头训练")

    # 训练（s模型更大，batch减半，学习率略低）
    results = model.train(
        data=str(PROJECT_ROOT.parent / "database" / "mobdrone_yolo_enhanced" / "dataset.yaml"),
        epochs=100,
        imgsz=640,
        batch=8,  # s模型更大，batch减半
        device=0,
        workers=8,
        project=str(PROJECT_ROOT / "runs" / "ultralytics"),
        name="loop_r2_yolo11s_cbam",
        optimizer="AdamW",
        lr0=0.001,  # 稍低学习率
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=5,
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
        patience=30,
        save_period=10,
        amp=True,
        exist_ok=True,
        verbose=True,
    )

    # 验证
    metrics = model.val()

    print("\n" + "=" * 60)
    print("第2轮训练B完成: YOLOv11s + CBAM + 修复后数据集")
    print("=" * 60)
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"各类别mAP@0.5: {metrics.box.map50_per_class}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")

    return results, metrics


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    train_yolo11s_cbam()