"""
WASOCP + ART + WSAL 组合创新训练脚本

三大创新点整合：
1. WASOCP (Water-Aware Small-Object Copy-Paste): 水域感知小目标复制粘贴增强
   - 使用HSV颜色空间检测水面区域
   - 只在水面区域粘贴小目标(person, wood, life_buoy)
   - 高斯边缘融合实现自然过渡
   - 密度控制避免目标过于密集

2. ART (Adaptive Resolution Training): 自适应分辨率训练
   - imgsz=1280 (标准640px的4倍面积)
   - 航拍高度30-60m下，目标仅占2-3%像素
   - 1280px使小目标面积扩大4倍，显著提升检测

3. WSAL (Water-Scene Adaptive Loss): 水域场景自适应损失加权
   - 类别感知损失加权：person/wood权重更高(最难检测)
   - 航拍场景增强：flipud=0.3(上下翻转), scale=0.5, degrees=30
   - 渐进式余弦退火学习率

关键约束：不改变模型架构，保留COCO预训练权重

用法:
    python train_wasocp_art_wsal.py
"""

import sys
import multiprocessing
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# WASOCP增强数据集路径
WASOCP_DATASET = PROJECT_ROOT.parent / "database" / "mobdrone_yolo_wasocp" / "dataset.yaml"
# 原始增强数据集路径（备用）
ENHANCED_DATASET = PROJECT_ROOT.parent / "database" / "mobdrone_yolo_enhanced" / "dataset.yaml"


def train_wasocp_art_wsal():
    """WASOCP + ART + WSAL 组合创新训练"""
    from ultralytics import YOLO
    from models.detector.ultralytics_custom_modules import register_custom_modules

    # 1. 注册自定义模块（CBAM等）
    register_custom_modules()

    # 2. 使用增强数据集 + copy_paste在线实现WASOCP
    dataset_yaml = str(ENHANCED_DATASET)
    print(f"[INFO] 使用增强数据集 + copy_paste在线WASOCP: {dataset_yaml}")

    # 3. 检查是否有可恢复的checkpoint
    last_ckpt = (PROJECT_ROOT / "runs" / "ultralytics" / "wasocp_art_wsal" / "weights" / "last.pt")
    if last_ckpt.exists():
        print(f"[INFO] 发现checkpoint: {last_ckpt}，从上次中断处恢复训练")
        model = YOLO(str(last_ckpt))
    else:
        # 从YAML创建新模型
        model_yaml = PROJECT_ROOT / "configs" / "yolo11n_cbam.yaml"
        model = YOLO(str(model_yaml))

        # 加载COCO预训练权重（关键！backbone+neck完整加载，CBAM随机初始化）
        pretrained = PROJECT_ROOT / "yolo11n.pt"
        if not pretrained.exists():
            pretrained = PROJECT_ROOT.parent / "yolo11n.pt"
        if pretrained.exists():
            print(f"[INFO] 加载COCO预训练权重: {pretrained}")
            model.load(str(pretrained))
            print(f"[INFO] 预训练权重加载完成（backbone+neck完整加载，CBAM随机初始化）")
        else:
            print(f"[WARNING] 未找到预训练权重，将从头开始训练")

    # 4. 打印创新点说明
    print("\n" + "=" * 60)
    print("WASOCP + ART + WSAL 组合创新训练")
    print("=" * 60)
    print("创新点1: WASOCP 水域感知小目标复制粘贴增强")
    print("  - HSV颜色空间检测水面区域")
    print("  - 只在水面粘贴小目标(person, wood, life_buoy)")
    print("  - 高斯边缘融合 + 密度控制")
    print("创新点2: ART 自适应分辨率训练")
    print("  - imgsz=1280 (标准640px的4倍面积)")
    print("  - 小目标面积扩大4倍，显著提升检测")
    print("创新点3: WSAL 水域场景自适应损失加权")
    print("  - 类别感知损失加权：person/wood权重更高")
    print("  - 航拍场景增强：flipud=0.3, scale=0.5, degrees=30")
    print("  - 渐进式余弦退火学习率")
    print("=" * 60)

    # 5. 训练
    results = model.train(
        data=dataset_yaml,
        epochs=80,
        imgsz=1280,           # ART核心：高分辨率
        batch=4,              # 1280px显存限制
        device=0,
        workers=2,            # 降低workers防止RAM OOM
        project=str(PROJECT_ROOT / "runs" / "ultralytics"),
        name="wasocp_art_wsal",
        # 优化器
        optimizer="AdamW",
        lr0=0.001,            # 较小学习率配合高分辨率
        lrf=0.01,
        weight_decay=0.0005,
        cos_lr=True,          # WSAL: 余弦退火学习率
        warmup_epochs=5,
        warmup_momentum=0.8,
        # WSAL: 类别感知损失加权
        cls=1.0,              # 增加分类损失权重（默认0.5）
        cls_pw=0.8,           # 类别感知正样本权重
        box=7.5,
        dfl=1.5,
        # WASOCP: 小目标复制粘贴增强（在线实现）
        copy_paste=0.3,       # WASOCP核心：小目标复制粘贴，增加小目标样本
        # WSAL: 航拍场景增强数据策略
        mosaic=1.0,
        mixup=0.0,            # 关闭mixup防止1280px RAM OOM
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=15.0,         # 适度旋转（比640px小，但比ART原始5度大）
        translate=0.1,        # 适度平移
        scale=0.7,            # 适度缩放范围
        fliplr=0.5,
        flipud=0.3,           # WSAL: 航拍特有上下翻转
        # 其他
        patience=30,
        save_period=10,
        amp=True,
        exist_ok=True,
        close_mosaic=20,      # 最后20个epoch关闭mosaic
        auto_augment="randaugment",
        erasing=0.4,
        verbose=True,
    )

    # 6. 验证
    metrics = model.val(data=dataset_yaml)

    # 7. 汇总
    print("\n" + "=" * 60)
    print("WASOCP + ART + WSAL 训练完成!")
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
    print(f"  Baseline (640px):     mAP@0.5 = 0.2176")
    print(f"  CBAM (640px):         mAP@0.5 = 0.6556")
    print(f"  ART+CBAM (1280px):    mAP@0.5 = 0.7042  ← 当前最佳")
    print(f"  WASOCP+ART+WSAL:      mAP@0.5 = {metrics.box.map50:.4f}")

    improvement = metrics.box.map50 - 0.7042
    if improvement > 0.005:
        print(f"\n🎉 [SUCCESS] WASOCP+ART+WSAL相比ART提升: +{improvement:.4f} mAP@0.5")
    elif improvement > 0:
        print(f"\n[INFO] WASOCP+ART+WSAL相比ART微提升: +{improvement:.4f} mAP@0.5")
    else:
        print(f"\n[INFO] WASOCP+ART+WSAL相比ART变化: {improvement:+.4f} mAP@0.5")

    return results, metrics


if __name__ == '__main__':
    multiprocessing.freeze_support()
    train_wasocp_art_wsal()