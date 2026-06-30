"""
Water Rescue Vision - YOLOv11n + CBAM 增强版训练脚本

创新点：在YOLOv11标准架构的PANet输出后插入CBAM注意力模块，
增强模型对水上救援场景关键特征的关注能力。

核心优势：
1. 保持标准backbone+neck架构，可加载COCO预训练权重
   - backbone + PANet neck架构完全相同，预训练权重可完整加载
   - CBAM层随机初始化（仅约5K参数，训练几个epoch即可收敛）
2. CBAM注意力模块增强多尺度特征的关键区域关注
   - 通道注意力关注"什么"特征重要
   - 空间注意力关注"哪里"重要
3. 参数量增加极少（约5K），不影响边缘部署效率

用法:
    python train_ultralytics_cbam.py
"""

import sys
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO
from models.detector.ultralytics_custom_modules import register_custom_modules


def verify_model():
    """验证CBAM增强版模型能否正确创建和前向传播

    Returns:
        YOLO: 创建的模型实例
        int: 模型参数量
    """
    import torch

    # 注册自定义模块
    register_custom_modules()

    # 从YAML创建模型
    model_yaml = PROJECT_ROOT / "configs" / "yolo11n_cbam.yaml"
    model = YOLO(str(model_yaml))

    # 参数量统计
    total_params = sum(p.numel() for p in model.model.parameters())
    trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)

    print(f"\n{'=' * 60}")
    print(f"YOLOv11n + CBAM 增强版模型验证")
    print(f"{'=' * 60}")
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")

    # 对比baseline参数量
    baseline_params = 2_624_080
    diff = total_params - baseline_params
    print(f"相比baseline增加参数量: {diff:,} ({diff / baseline_params * 100:.2f}%)")

    # 测试前向传播
    model.model.eval()
    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        y = model.model(x)

    if isinstance(y, (list, tuple)):
        print(f"前向传播输出: {len(y)}个张量")
        for i, yi in enumerate(y):
            if hasattr(yi, 'shape'):
                print(f"  输出[{i}] shape: {yi.shape}")
    elif hasattr(y, 'shape'):
        print(f"前向传播输出 shape: {y.shape}")
    else:
        print(f"前向传播输出类型: {type(y)}")

    print(f"模型验证通过！")
    print(f"{'=' * 60}\n")

    return model, total_params


def train_cbam_enhanced():
    """训练YOLOv11n + CBAM增强版"""

    # 1. 验证模型
    model, total_params = verify_model()

    # 2. 加载COCO预训练权重（关键！backbone+neck部分可以完整加载）
    pretrained_path = PROJECT_ROOT / "yolo11n.pt"
    if pretrained_path.exists():
        print(f"[INFO] 加载COCO预训练权重: {pretrained_path}")
        model.load(str(pretrained_path))
        print(f"[INFO] 预训练权重加载完成（backbone+neck部分匹配，CBAM层随机初始化）")
    else:
        print(f"[WARNING] 未找到预训练权重: {pretrained_path}")
        print(f"[WARNING] 将从头开始训练，收敛速度可能较慢")

    # 3. 训练
    results = model.train(
        data=str(PROJECT_ROOT.parent / "database" / "mobdrone_yolo" / "dataset.yaml"),
        epochs=100,
        imgsz=640,
        batch=16,
        device=0,
        workers=8,
        project=str(PROJECT_ROOT / "runs" / "ultralytics"),
        name="cbam_enhanced",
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
    print("YOLOv11n + CBAM 增强版训练完成!")
    print("=" * 60)
    print(f"mAP@0.5: {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
    print(f"各类别mAP@0.5: {metrics.box.map50_per_class}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")

    return results, metrics


if __name__ == "__main__":
    train_cbam_enhanced()