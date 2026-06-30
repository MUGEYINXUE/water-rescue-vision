"""
Water Rescue Vision - Ultralytics YOLOv11 改进版训练脚本

在ultralytics框架中集成自定义模块（BiFPN+CBAM），
训练改进版YOLOv11模型。

创新点：
1. BiFPN双向特征金字塔网络替代PANet
   - 自顶向下+自底向上双向特征融合
   - 相比PANet的单向路径，实现更丰富的多尺度特征交互
2. CBAM注意力模块增强关键特征
   - 在每个检测尺度融合输出后插入CBAM
   - 通道注意力关注"什么"特征重要
   - 空间注意力关注"哪里"重要

用法:
    python train_ultralytics_enhanced.py
"""

import sys
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO
from models.detector.ultralytics_custom_modules import register_custom_modules


def train_enhanced():
    """训练改进版YOLOv11（BiFPN+CBAM）"""

    # 1. 注册自定义模块（必须在创建模型之前调用）
    register_custom_modules()

    # 2. 从YAML创建模型
    # 注意：由于架构与标准YOLOv11不同（BiFPN替代PANet+CBAM），
    # 无法直接加载COCO预训练权重，模型将从头训练
    model_yaml = PROJECT_ROOT / "configs" / "yolo11n_bifpn_cbam.yaml"
    model = YOLO(str(model_yaml))

    # 打印模型信息
    total_params = sum(p.numel() for p in model.model.parameters())
    print(f"\n{'=' * 60}")
    print(f"改进版YOLOv11n (BiFPN+CBAM)")
    print(f"参数量: {total_params:,}")
    print(f"{'=' * 60}\n")

    # 3. 训练
    results = model.train(
        data=str(PROJECT_ROOT.parent / "database" / "mobdrone_yolo" / "dataset.yaml"),
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        workers=8,
        project=str(PROJECT_ROOT / "runs" / "ultralytics"),
        name="enhanced_bifpn_cbam",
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

    # 4. 验证
    metrics = model.val()

    print("\n" + "=" * 60)
    print("改进版训练完成!")
    print("=" * 60)
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"各类别mAP@0.5: {metrics.box.map50_per_class}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")

    return results, metrics


if __name__ == "__main__":
    train_enhanced()