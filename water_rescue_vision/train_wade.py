"""
Water Rescue Vision - YOLOv11n + WADE 增强版训练脚本

创新点：水域场景感知增强检测模块 (Water-Aware Detection Enhancement)

核心创新思想：
  水上救援场景有一个独特的先验知识——目标必然出现在水域中或水域边缘。
  WADE利用这个先验，通过"水域引导空间注意力"(WGSA)调制检测特征图：
  - 在水域区域增强特征响应（目标更可能出现在这里）
  - 在非水域区域抑制特征响应（减少陆地误检）

与CBAM的区别：
  - CBAM: 数据驱动的通用注意力（通道+空间），不利用场景先验
  - WADE: 场景先验驱动的空间注意力，利用"目标在水域"的领域知识

核心优势：
1. 保持标准backbone+neck架构，可加载COCO预训练权重
2. WADE模块参数量极小（仅约12K），不影响边缘部署效率
3. 隐式水域感知——无需分割标签，通过检测loss自动学习
4. 可学习的缩放因子α，初始化为0，确保训练初期不干扰特征

用法:
    python train_wade.py
"""

import sys
import multiprocessing
from pathlib import Path

# Windows multiprocessing fix
multiprocessing.freeze_support()

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO
from models.detector.ultralytics_custom_modules import register_custom_modules


def verify_model():
    """验证WADE增强版模型能否正确创建和前向传播

    Returns:
        YOLO: 创建的模型实例
        int: 模型参数量
    """
    import torch

    # 注册自定义模块
    register_custom_modules()

    # 从YAML创建模型
    model_yaml = PROJECT_ROOT / "configs" / "yolo11n_wade.yaml"
    model = YOLO(str(model_yaml))

    # 参数量统计
    total_params = sum(p.numel() for p in model.model.parameters())
    trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)

    sep = "=" * 60
    print(f"\n{sep}")
    print("YOLOv11n + WADE 增强版模型验证")
    print(sep)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")

    # 对比baseline参数量
    baseline_params = 2_624_080
    diff = total_params - baseline_params
    print(f"相比baseline增加参数量: {diff:,} ({diff / baseline_params * 100:.2f}%)")

    # 检查WADE层
    wade_params = 0
    for name, module in model.model.named_modules():
        if "WADE" in type(module).__name__:
            params = sum(p.numel() for p in module.parameters())
            wade_params += params
            print(f"  WADE层 {name}: {params:,} params, channels={module.channels}")
    print(f"  WADE总参数量: {wade_params:,}")

    # 测试前向传播
    model.model.eval()
    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        y = model.model(x)

    if isinstance(y, (list, tuple)):
        print(f"前向传播输出: {len(y)}个张量")
        for i, yi in enumerate(y):
            if hasattr(yi, "shape"):
                print(f"  输出[{i}] shape: {yi.shape}")
    elif hasattr(y, "shape"):
        print(f"前向传播输出 shape: {y.shape}")

    print(f"模型验证通过！")
    print(sep + "\n")

    return model, total_params


def train_wade_enhanced():
    """训练YOLOv11n + WADE增强版"""

    # 1. 验证模型
    model, total_params = verify_model()

    # 2. 加载COCO预训练权重（关键！backbone+neck部分可以完整加载）
    pretrained_path = PROJECT_ROOT / "yolo11n.pt"
    if pretrained_path.exists():
        print(f"[INFO] 加载COCO预训练权重: {pretrained_path}")
        model.load(str(pretrained_path))
        print(f"[INFO] 预训练权重加载完成（backbone+neck部分匹配，WADE层随机初始化）")
    else:
        print(f"[WARNING] 未找到预训练权重: {pretrained_path}")
        print(f"[WARNING] 将从头开始训练，收敛速度可能较慢")

    # 3. 训练
    results = model.train(
        data=str(PROJECT_ROOT.parent / "database" / "mobdrone_yolo_enhanced" / "dataset.yaml"),
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        workers=4,
        project=str(PROJECT_ROOT / "runs" / "ultralytics"),
        name="wade_enhanced",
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

    sep = "=" * 60
    print(f"\n{sep}")
    print("YOLOv11n + WADE 增强版训练完成!")
    print(sep)
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"各类别mAP@0.5: {metrics.box.map50_per_class}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")

    return results, metrics


if __name__ == "__main__":
    train_wade_enhanced()