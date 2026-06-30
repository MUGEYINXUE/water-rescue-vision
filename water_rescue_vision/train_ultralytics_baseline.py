"""
Water Rescue Vision - Ultralytics YOLOv11 Baseline训练脚本

使用ultralytics官方框架训练YOLOv11 baseline模型，
快速获取MOBDrone数据集上的可用检测结果。

用法:
    python train_ultralytics_baseline.py
"""

from ultralytics import YOLO
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent
DATA_ROOT = PROJECT_ROOT.parent / "database" / "mobdrone_yolo"
DATASET_YAML = DATA_ROOT / "dataset.yaml"

def train_baseline():
    """训练YOLOv11n baseline"""
    # 加载COCO预训练模型
    model = YOLO("yolo11n.pt")
    
    # 训练
    results = model.train(
        data=str(DATASET_YAML),
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,  # 使用GPU 0
        workers=8,
        project=str(PROJECT_ROOT / "runs" / "ultralytics"),
        name="baseline_yolo11n",
        # 优化器
        optimizer="AdamW",
        lr0=0.002,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=10,
        warmup_momentum=0.8,
        # 增强策略
        mosaic=1.0,
        mixup=0.15,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.9,
        fliplr=0.5,
        # 其他
        patience=20,
        save_period=10,
        amp=True,
        exist_ok=True,
        verbose=True,
    )
    
    # 验证
    metrics = model.val()
    
    print("\n" + "=" * 60)
    print("Baseline训练完成!")
    print("=" * 60)
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"各类别mAP@0.5: {metrics.box.map50_per_class}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    
    return results, metrics


if __name__ == "__main__":
    train_baseline()