"""
优化循环第2轮：修复val划分 + YOLOv11s更大模型

关键改进：
1. 修复验证集surfboard样本不足问题
   - 将DJI_0804_0014_50m_3（302帧，223个surfboard实例）从train移到val
   - val中surfboard实例从2个增加到225个
2. 尝试YOLOv11s更大模型（参数量约9.4M vs YOLOv11n的2.6M）

第1轮结果（YOLOv11n + CBAM + 增强数据集）：
- mAP@0.5 = 0.4802, mAP@0.5:0.95 = 0.2219
- person: 0.5831, boat: 0.9668, surfboard: 0.0000, wood: 0.3002, life_buoy: 0.5508
- surfboard验证集仅2个实例，AP不可靠

第2轮目标：
- surfboard AP从0.0000提升到可接受水平（>0.3）
- 整体mAP@0.5提升（>0.50）
- 对比YOLOv11n vs YOLOv11s在修复后数据集上的表现
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO
from models.detector.ultralytics_custom_modules import register_custom_modules


def train_yolo11n_cbam_fixed():
    """第2轮训练A：YOLOv11n + CBAM + 修复后数据集

    使用修复后的增强数据集重新训练YOLOv11n+CBAM，
    验证val中surfboard样本增加后mAP是否提升。
    """
    register_custom_modules()

    # 从YAML创建模型
    model_yaml = PROJECT_ROOT / "configs" / "yolo11n_cbam.yaml"
    model = YOLO(str(model_yaml))

    # 加载COCO预训练权重
    pretrained_path = PROJECT_ROOT.parent / "yolo11n.pt"
    if pretrained_path.exists():
        print(f"[INFO] 加载COCO预训练权重: {pretrained_path}")
        model.load(str(pretrained_path))
    else:
        print(f"[WARNING] 未找到COCO预训练权重: {pretrained_path}")

    # 训练
    results = model.train(
        data=str(PROJECT_ROOT.parent / "database" / "mobdrone_yolo_enhanced" / "dataset.yaml"),
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        workers=8,
        project=str(PROJECT_ROOT / "runs" / "ultralytics"),
        name="loop_r2_yolo11n_cbam_fixed",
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
        patience=30,
        save_period=10,
        amp=True,
        exist_ok=True,
        verbose=True,
    )

    # 验证
    metrics = model.val()

    print("\n" + "=" * 60)
    print("第2轮训练A完成: YOLOv11n + CBAM + 修复后数据集")
    print("=" * 60)
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"各类别mAP@0.5: {metrics.box.map50_per_class}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")

    return results, metrics


def train_yolo11s_cbam():
    """第2轮训练B：YOLOv11s + CBAM + 修复后数据集

    使用YOLOv11s（更大模型）训练，参数量约9.4M（vs YOLOv11n的2.6M）。
    更大模型有更强的特征提取能力，可能提升小目标（surfboard）的检测。
    """
    register_custom_modules()

    # 从YAML创建模型（使用s scale）
    model_yaml = PROJECT_ROOT / "configs" / "yolo11n_cbam.yaml"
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


def train_yolo11s_standard():
    """第2轮训练C：标准YOLOv11s（不含CBAM）+ 修复后数据集

    作为对比基线，验证CBAM是否真的有效。
    """
    # 使用标准YOLOv11s预训练权重
    model = YOLO("yolo11s.pt")

    # 训练
    results = model.train(
        data=str(PROJECT_ROOT.parent / "database" / "mobdrone_yolo_enhanced" / "dataset.yaml"),
        epochs=100,
        imgsz=640,
        batch=8,
        device=0,
        workers=8,
        project=str(PROJECT_ROOT / "runs" / "ultralytics"),
        name="loop_r2_yolo11s_standard",
        optimizer="AdamW",
        lr0=0.001,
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
    print("第2轮训练C完成: 标准YOLOv11s + 修复后数据集")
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

    # 训练顺序：
    # 1. 先训练YOLOv11n+CBAM（修复后数据集），训练更快
    # 2. 再训练YOLOv11s+CBAM（更大模型）
    # 3. 最后训练标准YOLOv11s（对比基线）

    print("=" * 60)
    print("优化循环第2轮开始")
    print("=" * 60)
    print("1. YOLOv11n + CBAM + 修复后数据集（快速验证）")
    print("2. YOLOv11s + CBAM + 修复后数据集（更大模型）")
    print("3. 标准YOLOv11s + 修复后数据集（对比基线）")

    # 第1步：YOLOv11n + CBAM
    print("\n>>> 开始训练A: YOLOv11n + CBAM + 修复后数据集")
    results_a, metrics_a = train_yolo11n_cbam_fixed()

    # 第2步：YOLOv11s + CBAM
    print("\n>>> 开始训练B: YOLOv11s + CBAM + 修复后数据集")
    results_b, metrics_b = train_yolo11s_cbam()

    # 第3步：标准YOLOv11s
    print("\n>>> 开始训练C: 标准YOLOv11s + 修复后数据集")
    results_c, metrics_c = train_yolo11s_standard()

    # 汇总对比
    print("\n" + "=" * 60)
    print("第2轮训练汇总对比")
    print("=" * 60)
    print(f"{'模型':<30} {'mAP@0.5':>10} {'mAP@0.5:0.95':>14}")
    print("-" * 56)
    print(f"{'R1: YOLOv11n+CBAM(旧val)':<30} {0.4802:>10.4f} {0.2219:>14.4f}")
    print(f"{'R2-A: YOLOv11n+CBAM(修复val)':<30} {metrics_a.box.map50:>10.4f} {metrics_a.box.map:>14.4f}")
    print(f"{'R2-B: YOLOv11s+CBAM(修复val)':<30} {metrics_b.box.map50:>10.4f} {metrics_b.box.map:>14.4f}")
    print(f"{'R2-C: 标准YOLOv11s(修复val)':<30} {metrics_c.box.map50:>10.4f} {metrics_c.box.map:>14.4f}")