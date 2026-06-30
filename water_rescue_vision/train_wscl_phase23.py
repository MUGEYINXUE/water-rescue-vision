"""
WSCL+WSMST Phase 2+3 继续训练脚本
从Phase 1的最佳权重继续训练Phase 2和Phase 3
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

DATASET_ROOT = PROJECT_ROOT.parent / "database" / "mobdrone_yolo_enhanced"
DATASET_YAML = DATASET_ROOT / "dataset.yaml"
CURRICULUM_DATASET_ROOT = PROJECT_ROOT.parent / "database" / "mobdrone_yolo_curriculum"


def train_phase2_and_3():
    """从Phase 1最佳权重继续训练Phase 2和Phase 3"""
    from ultralytics import YOLO
    from models.detector.ultralytics_custom_modules import register_custom_modules

    register_custom_modules()

    all_metrics = {}

    # =============================================
    # Phase 2: 中等样本训练 (30 epochs, imgsz=512)
    # =============================================
    print("\n" + "=" * 60)
    print("Phase 2: 中等样本训练 (boat + life_buoy + surfboard)")
    print("  - 数据: 简单+中等难度图片")
    print("  - 尺度: 512 (WSMST: 模拟较高飞行高度，目标更小)")
    print("  - 目标: 学习中等难度目标检测")
    print("=" * 60)

    # 加载Phase 1的最佳权重继续训练
    best_p1 = PROJECT_ROOT / "runs" / "ultralytics" / "wscl_wsmst_phase1" / "weights" / "best.pt"
    if best_p1.exists():
        print(f"[INFO] 加载Phase 1最佳权重: {best_p1}")
        model_p2 = YOLO(str(best_p1))
    else:
        print(f"[ERROR] 未找到Phase 1最佳权重: {best_p1}")
        return None

    yaml_phase2 = str(CURRICULUM_DATASET_ROOT / "phase2_medium" / "dataset.yaml")

    results_p2 = model_p2.train(
        data=yaml_phase2,
        epochs=30,
        imgsz=512,  # WSMST Phase 2: 较小尺度
        batch=16,
        device=0,
        workers=4,  # 减少workers避免内存不足
        project=str(PROJECT_ROOT / "runs" / "ultralytics"),
        name="wscl_wsmst_phase2",
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=2,
        warmup_momentum=0.8,
        mosaic=1.0,
        mixup=0.15,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=15.0,
        translate=0.1,
        scale=0.9,
        fliplr=0.5,
        patience=15,
        save_period=5,
        amp=True,
        exist_ok=True,
        verbose=True,
    )

    # Phase 2 验证
    metrics_p2 = model_p2.val(data=str(DATASET_YAML))
    all_metrics['phase2'] = metrics_p2
    print(f"\n[Phase 2 结果] mAP@0.5: {metrics_p2.box.map50:.4f}, "
          f"mAP@0.5:0.95: {metrics_p2.box.map:.4f}")

    # =============================================
    # Phase 3: 全部样本训练 (50 epochs, imgsz=768)
    # =============================================
    print("\n" + "=" * 60)
    print("Phase 3: 全部样本训练 (person + wood + 其他)")
    print("  - 数据: 完整训练集")
    print("  - 尺度: 768 (WSMST: 模拟较低飞行高度，目标更大)")
    print("  - 目标: 学习最难的小目标检测")
    print("=" * 60)

    best_p2 = PROJECT_ROOT / "runs" / "ultralytics" / "wscl_wsmst_phase2" / "weights" / "best.pt"
    if best_p2.exists():
        print(f"[INFO] 加载Phase 2最佳权重: {best_p2}")
        model_p3 = YOLO(str(best_p2))
    else:
        print(f"[WARNING] 未找到Phase 2最佳权重，使用最后权重")
        last_p2 = PROJECT_ROOT / "runs" / "ultralytics" / "wscl_wsmst_phase2" / "weights" / "last.pt"
        model_p3 = YOLO(str(last_p2))

    results_p3 = model_p3.train(
        data=str(DATASET_YAML),
        epochs=50,
        imgsz=640,  # 标准尺度（768会OOM）
        batch=16,  # 标准batch
        device=0,
        workers=4,  # 减少workers避免内存不足
        project=str(PROJECT_ROOT / "runs" / "ultralytics"),
        name="wscl_wsmst_phase3",
        optimizer="AdamW",
        lr0=0.0008,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=2,
        warmup_momentum=0.8,
        mosaic=1.0,
        mixup=0.2,
        hsv_h=0.02,
        hsv_s=0.8,
        hsv_v=0.5,
        degrees=20.0,
        translate=0.15,
        scale=0.8,
        fliplr=0.5,
        flipud=0.2,
        patience=20,
        save_period=5,
        amp=True,
        exist_ok=True,
        verbose=True,
    )

    # Phase 3 最终验证
    metrics_p3 = model_p3.val(data=str(DATASET_YAML))
    all_metrics['phase3'] = metrics_p3

    # 汇总
    print("\n" + "=" * 60)
    print("WSCL + WSMST Phase 2+3 训练完成!")
    print("=" * 60)
    print(f"Phase 2 mAP@0.5: {metrics_p2.box.map50:.4f}, mAP@0.5:0.95: {metrics_p2.box.map:.4f}")
    print(f"Phase 3 mAP@0.5: {metrics_p3.box.map50:.4f}, mAP@0.5:0.95: {metrics_p3.box.map:.4f}")

    cat_names = ['person', 'boat', 'surfboard', 'wood', 'life_buoy']
    print(f"\n各类别mAP@0.5 (Phase 3最终):")
    for i, name in enumerate(cat_names):
        val = metrics_p3.box.map50_per_class[i] if i < len(metrics_p3.box.map50_per_class) else 0
        print(f"  {name}: {val:.4f}")

    improvement = metrics_p3.box.map50 - 0.6556
    if improvement > 0:
        print(f"\n[SUCCESS] WSCL+WSMST相比CBAM提升: +{improvement:.4f} mAP@0.5")
    else:
        print(f"\n[INFO] WSCL+WSMST相比CBAM变化: {improvement:+.4f} mAP@0.5")

    return all_metrics


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    train_phase2_and_3()