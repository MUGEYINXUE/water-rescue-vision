"""恢复WADE模型训练"""
import sys
import multiprocessing
from pathlib import Path

# Windows multiprocessing fix
multiprocessing.freeze_support()

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO
from models.detector.ultralytics_custom_modules import register_custom_modules


def main():
    # 注册自定义模块
    register_custom_modules()

    # 从上次保存的权重恢复训练
    last_weights = PROJECT_ROOT / "runs" / "ultralytics" / "wade_enhanced" / "weights" / "last.pt"
    model = YOLO(str(last_weights))

    print(f"[INFO] 从 {last_weights} 恢复训练")

    results = model.train(
        data=str(PROJECT_ROOT.parent / "database" / "mobdrone_yolo_enhanced" / "dataset.yaml"),
        epochs=100,
        imgsz=640,
        batch=8,
        device=0,
        workers=4,
        project=str(PROJECT_ROOT / "runs" / "ultralytics"),
        name="wade_enhanced",
        # 优化器
        optimizer="AdamW",
        lr0=0.002,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=3,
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
        resume=True,
        verbose=True,
    )

    # 验证
    metrics = model.val()

    sep = "=" * 60
    print(f"\n{sep}")
    print("YOLOv11n + WADE 增强版训练完成!")
    print(sep)
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"各类别mAP@0.5: {metrics.box.map50_per_class}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")


if __name__ == '__main__':
    main()