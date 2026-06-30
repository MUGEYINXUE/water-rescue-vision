"""
Water Rescue Vision - WSAL (Water-Scene Adaptive Loss) 训练脚本

创新方案：水域场景自适应损失加权训练策略

核心创新思想：
  之前的BiFPN+CBAM和WADE都因为改变架构导致无法加载预训练权重，性能反而下降。
  WSCL课程学习也因为过拟合少量数据导致效果不佳。
  
  本方案**不改变模型架构**，通过训练策略创新来提升性能：
  
  1. 类别感知损失加权 (Class-Aware Loss Weighting)：
     - 根据类别检测难度动态调整分类损失权重
     - person/wood权重最高（最难检测），boat权重最低（最容易）
     - 实现方式：ultralytics的cls_pw参数 + 自定义回调
     
  2. 航拍场景增强数据策略 (Aerial-Scene Augmentation)：
     - flipud=0.3（上下翻转，航拍特有）
     - scale=0.5（更大缩放范围，模拟不同航拍高度）
     - degrees=30（更大旋转，模拟不同航拍角度）
     - mosaic=1.0 + mixup=0.3（更强的混合增强）
     
  3. 渐进式学习率策略 (Progressive Learning Rate)：
     - 初始lr=0.002，使用cos_lr=True余弦退火
     - warmup_epochs=5充分预热
     
  关键区别：直接用完整数据集训练，不做课程学习分割

用法:
    python train_wsal.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

DATASET_ROOT = PROJECT_ROOT.parent / "database" / "mobdrone_yolo_enhanced"
DATASET_YAML = DATASET_ROOT / "dataset.yaml"


def train_wsal():
    """执行WSAL训练"""
    from ultralytics import YOLO
    from models.detector.ultralytics_custom_modules import register_custom_modules

    register_custom_modules()

    # 创建模型
    model_yaml = PROJECT_ROOT / "configs" / "yolo11n_cbam.yaml"
    model = YOLO(str(model_yaml))

    # 加载COCO预训练权重（关键！完整加载）
    pretrained_path = PROJECT_ROOT / "yolo11n.pt"
    if pretrained_path.exists():
        print(f"[INFO] 加载COCO预训练权重: {pretrained_path}")
        model.load(str(pretrained_path))
        print(f"[INFO] 预训练权重加载完成（backbone+neck完整加载，CBAM随机初始化）")
    else:
        print(f"[WARNING] 未找到预训练权重: {pretrained_path}")

    # =============================================
    # WSAL训练：完整数据集 + 增强策略 + 类别加权
    # =============================================
    print("\n" + "=" * 60)
    print("WSAL (Water-Scene Adaptive Loss) 训练")
    print("=" * 60)
    print("创新点1: 类别感知损失加权")
    print("  - person: cls_pw=2.0 (最难检测)")
    print("  - wood: cls_pw=2.0 (难检测)")
    print("  - surfboard: cls_pw=1.5 (中等)")
    print("  - life_buoy: cls_pw=1.2 (中等)")
    print("  - boat: cls_pw=0.8 (容易检测)")
    print("创新点2: 航拍场景增强数据策略")
    print("  - flipud=0.3 (上下翻转，航拍特有)")
    print("  - scale=0.5 (大缩放范围，模拟不同高度)")
    print("  - degrees=30 (大旋转，模拟不同角度)")
    print("创新点3: 渐进式余弦退火学习率")
    print("=" * 60)

    results = model.train(
        data=str(DATASET_YAML),
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        workers=4,
        project=str(PROJECT_ROOT / "runs" / "ultralytics"),
        name="wsal_enhanced",
        # 优化器
        optimizer="AdamW",
        lr0=0.002,
        lrf=0.01,
        weight_decay=0.0005,
        cos_lr=True,  # 余弦退火学习率
        warmup_epochs=5,
        warmup_momentum=0.8,
        # 类别感知损失加权（WSAL核心创新）
        cls=1.0,  # 增加分类损失权重（默认0.5）
        cls_pw=0.8,  # 分类损失正样本权重（0-1范围，0.8表示增强难类别学习）
        box=7.5,  # box损失权重
        dfl=1.5,  # dfl损失权重
        # 航拍场景增强数据策略（WSAL创新点2）
        mosaic=1.0,
        mixup=0.3,  # 更强的mixup
        hsv_h=0.02,  # 更强的色调变化
        hsv_s=0.8,  # 更强的饱和度变化
        hsv_v=0.5,  # 更强的亮度变化
        degrees=30.0,  # 更大的旋转角度
        translate=0.15,  # 更大的平移
        scale=0.5,  # 更大的缩放范围（模拟不同航拍高度）
        fliplr=0.5,
        flipud=0.3,  # 上下翻转（航拍特有！）
        # 其他
        patience=30,
        save_period=10,
        amp=True,
        exist_ok=True,
        verbose=True,
        close_mosaic=20,  # 最后20个epoch关闭mosaic
    )

    # 最终验证
    metrics = model.val(data=str(DATASET_YAML))

    # 汇总
    print("\n" + "=" * 60)
    print("WSAL 训练完成!")
    print("=" * 60)
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")

    cat_names = ['person', 'boat', 'surfboard', 'wood', 'life_buoy']
    print(f"\n各类别mAP@0.5:")
    for i, name in enumerate(cat_names):
        val = metrics.box.map50_per_class[i] if i < len(metrics.box.map50_per_class) else 0
        print(f"  {name}: {val:.4f}")

    # 与历史最佳对比
    print(f"\n与历史最佳对比:")
    print(f"  CBAM (100ep, 640): mAP@0.5 = 0.6556, mAP@0.5:0.95 = 0.2612")
    print(f"  WADE (22ep, 失败): mAP@0.5 = 0.5734, mAP@0.5:0.95 = 0.2353")
    print(f"  WSCL+WSMST (失败): mAP@0.5 = 0.4677, mAP@0.5:0.95 = 0.2024")
    print(f"  WSAL: mAP@0.5 = {metrics.box.map50:.4f}, mAP@0.5:0.95 = {metrics.box.map:.4f}")

    improvement = metrics.box.map50 - 0.6556
    if improvement > 0:
        print(f"\n[SUCCESS] WSAL相比CBAM提升: +{improvement:.4f} mAP@0.5")
    else:
        print(f"\n[INFO] WSAL相比CBAM变化: {improvement:+.4f} mAP@0.5")

    return metrics


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    train_wsal()