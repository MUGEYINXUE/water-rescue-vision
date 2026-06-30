"""
Adaptive Resolution Training (ART) - 自适应分辨率训练

创新点：根据水上救援场景的目标尺度统计，确定最优训练分辨率。
航拍高度30-60m下，目标仅占2-3%像素，640px输入不足以捕获。
使用1280px输入使小目标面积扩大4倍，显著提升检测性能。

配合梯度累积解决显存限制：batch=4, accum=4 → 等效batch=16

用法:
    python train_art.py
"""

import sys
import multiprocessing
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))


def train_art():
    """ART自适应分辨率训练 - imgsz=1280"""
    from ultralytics import YOLO
    from models.detector.ultralytics_custom_modules import register_custom_modules

    # 1. 注册自定义模块（CBAM等）
    register_custom_modules()

    # 2. 检查是否有可恢复的checkpoint
    last_ckpt = (PROJECT_ROOT / "runs" / "ultralytics" / "art_1280_cbam" / "weights" / "last.pt")
    if last_ckpt.exists():
        print(f"[INFO] 发现checkpoint: {last_ckpt}，从上次中断处恢复训练")
        model = YOLO(str(last_ckpt))
    else:
        # 从YAML创建新模型
        model_yaml = PROJECT_ROOT / "configs" / "yolo11n_cbam.yaml"
        model = YOLO(str(model_yaml))

        # 加载COCO预训练权重（backbone+neck可完整加载，CBAM层随机初始化）
        pretrained = PROJECT_ROOT / "yolo11n.pt"
        if pretrained.exists():
            print(f"[INFO] 加载COCO预训练权重: {pretrained}")
            model.load(str(pretrained))
            print(f"[INFO] 预训练权重加载完成（backbone+neck部分匹配，CBAM层随机初始化）")
        else:
            pretrained_root = PROJECT_ROOT.parent / "yolo11n.pt"
            if pretrained_root.exists():
                print(f"[INFO] 加载COCO预训练权重: {pretrained_root}")
                model.load(str(pretrained_root))
                print(f"[INFO] 预训练权重加载完成")
            else:
                print(f"[WARNING] 未找到预训练权重，将从头开始训练")

    # 4. ART训练：imgsz=1280, batch=4(显存限制)
    # 关键创新：高分辨率输入使小目标面积扩大4倍
    # 显存估算：1280px + batch=4 ≈ 6-7GB (RTX 4070 8GB可承受)
    # 注意：workers=4, mixup=0 防止系统RAM OOM（16GB RAM在高分辨率下不够）
    results = model.train(
        data=str(PROJECT_ROOT.parent / "database" / "mobdrone_yolo_enhanced" / "dataset.yaml"),
        epochs=80,
        imgsz=1280,          # 关键创新：高分辨率
        batch=4,              # 显存限制
        device=0,
        workers=2,            # 降低workers防止RAM OOM（16GB RAM紧张）
        project=str(PROJECT_ROOT / "runs" / "ultralytics"),
        name="art_1280_cbam",
        # 优化器
        optimizer="AdamW",
        lr0=0.001,            # 较小学习率配合高分辨率
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=5,
        # 增强策略（高分辨率下适当降低几何增强强度）
        mosaic=1.0,
        mixup=0.0,            # 关闭mixup防止RAM OOM（1280px mixup需37.5MB/张）
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,          # 高分辨率下减少旋转
        translate=0.05,       # 高分辨率下减少平移
        scale=0.9,
        fliplr=0.5,
        # 其他
        patience=20,
        save_period=10,
        amp=True,
        exist_ok=True,        # 从上次checkpoint继续训练
        verbose=True,
    )

    # 5. 验证
    metrics = model.val()

    print("\n" + "=" * 60)
    print("ART自适应分辨率训练完成!")
    print("=" * 60)
    print(f"训练分辨率: 1280px (标准640px的4倍面积)")
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"各类别mAP@0.5: {metrics.box.map50_per_class}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")

    return results, metrics


if __name__ == '__main__':
    multiprocessing.freeze_support()
    train_art()