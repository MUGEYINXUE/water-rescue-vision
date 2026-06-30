"""WADE模型验证脚本"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from ultralytics import YOLO
from models.detector.ultralytics_custom_modules import register_custom_modules


def verify_wade_model():
    """验证WADE增强版模型能否正确创建和前向传播"""
    # 注册自定义模块
    register_custom_modules()

    # 加载WADE模型
    model_yaml = PROJECT_ROOT / "configs" / "yolo11n_wade.yaml"
    model = YOLO(str(model_yaml))

    # 参数量统计
    total_params = sum(p.numel() for p in model.model.parameters())
    trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)

    sep = "=" * 60
    print(f"\n{sep}")
    print("YOLOv11n + WADE 模型验证")
    print(sep)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")

    # 对比baseline参数量
    baseline_params = 2_624_080
    diff = total_params - baseline_params
    print(f"相比baseline增加参数量: {diff:,} ({diff / baseline_params * 100:.2f}%)")

    # 检查WADE层
    print("\n--- WADE层详情 ---")
    wade_params = 0
    for name, module in model.model.named_modules():
        if "WADE" in type(module).__name__:
            params = sum(p.numel() for p in module.parameters())
            wade_params += params
            print(f"  {name}: {params:,} params, channels={module.channels}")

    print(f"  WADE总参数量: {wade_params:,}")

    # 测试前向传播
    print("\n--- 前向传播测试 ---")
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
    else:
        print(f"前向传播输出类型: {type(y)}")

    # 梯度流测试
    print("\n--- 梯度流测试 ---")
    model.model.train()
    x = torch.randn(2, 3, 640, 640, requires_grad=True)
    y = model.model(x)
    # 处理不同输出格式
    if isinstance(y, dict):
        loss = sum(v.sum() for v in y.values() if hasattr(v, "sum"))
    elif isinstance(y, (list, tuple)):
        loss = sum(yi.sum() for yi in y if hasattr(yi, "sum"))
    else:
        loss = y.sum()
    loss.backward()
    print(f"输入梯度存在: {x.grad is not None}")
    if x.grad is not None:
        print(f"输入梯度范数: {x.grad.norm():.4f}")

    print(f"\n模型验证通过！")
    print(sep)

    return model, total_params


if __name__ == "__main__":
    verify_wade_model()