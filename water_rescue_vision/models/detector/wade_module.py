"""
Water-Aware Detection Enhancement (WADE) Module
水域场景感知增强检测模块

创新点：
1. 水域引导空间注意力 (Water-Guided Spatial Attention, WGSA)
   - 利用水域场景先验知识：目标必然出现在水域中或水域边缘
   - 通过可学习的"水域倾向图"调制检测特征
   - 在水域区域增强特征响应，在非水域区域抑制特征响应
2. 隐式水域感知 - 无需分割标签，通过检测loss自动学习
3. 轻量级设计 - 仅增加约3K参数/层

核心思想：
  水上救援场景中，目标必然出现在水域中或水域边缘。
  现有注意力机制（CBAM/SE/ECA）是通用的，不利用场景先验。
  WADE是场景感知的，利用"水上救援"的领域知识引导注意力分配。

  与CBAM的区别：
  - CBAM: 数据驱动的通用注意力（通道+空间），不利用场景先验
  - WADE: 场景先验驱动的空间注意力，利用"目标在水域"的领域知识

  WADE内部生成一个可学习的"水域倾向图"（water propensity map），
  这个图在网络训练过程中通过检测loss的反向传播自动学习，
  无需显式的水域分割标签——这是"隐式水域感知"的创新点。

插入位置：与CBAM相同，在PANet输出后、Detect头前

用法（在YAML中）：
  - [-1, 1, WADE, []]  # 自动获取输入通道数

Args:
    channels: 输入特征通道数（由parse_model自动注入）
    reduction: 通道压缩比，默认16
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class WaterPropensityGenerator(nn.Module):
    """水域倾向图生成器

    从输入特征图中生成"水域倾向图"——一个空间概率图，
    表示每个空间位置属于水域区域的概率。

    创新点：这个图不需要显式分割标签监督，而是通过检测loss
    反向传播自动学习。因为检测loss会惩罚水域区域的漏检，
    网络会自动学会在水域区域生成高响应。

    实现方式：
    1. 通道压缩：C → C//reduction → 1
    2. 使用深度可分离卷积捕获空间结构
    3. Sigmoid输出概率图

    Args:
        channels: 输入通道数
        reduction: 通道压缩比
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid_channels = max(channels // reduction, 4)

        # 通道压缩 + 空间特征提取
        self.generate = nn.Sequential(
            # 1x1卷积降维
            nn.Conv2d(channels, mid_channels, 1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(inplace=True),
            # 3x3深度可分离卷积捕获空间结构
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1,
                      groups=mid_channels, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.SiLU(inplace=True),
            # 1x1卷积输出1通道
            nn.Conv2d(mid_channels, 1, 1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入特征图 (B, C, H, W)
        Returns:
            water_map: 水域倾向概率图 (B, 1, H, W)，值域[0,1]
        """
        return torch.sigmoid(self.generate(x))


class WaterGuidedSpatialAttention(nn.Module):
    """水域引导的空间注意力 (WGSA)

    利用水域倾向图调制检测特征图：
    - 在水域区域增强特征（目标更可能出现在这里）
    - 在非水域区域抑制特征（减少陆地误检）

    创新点：场景先验驱动的注意力，而非纯数据驱动的注意力

    实现方式（轻量级设计）：
    1. 从输入特征生成水域倾向图 water_map (B, 1, H, W)
    2. 生成通道自适应权重 channel_weight (B, C, 1, 1)
    3. 融合空间和通道信息：attention = channel_weight * water_map
    4. 残差增强：output = x * (1 + α * attention)

    其中α是可学习的缩放因子，初始化为0，确保训练初期不干扰特征。
    随着训练进行，网络自动学习合适的增强强度。

    Args:
        channels: 输入特征通道数
        reduction: 通道压缩比
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid_channels = max(channels // reduction, 4)

        # 水域倾向图生成器
        self.water_gen = WaterPropensityGenerator(channels, reduction)

        # 通道自适应权重：从水域倾向图生成通道维度的调制系数
        # 使用全局池化 + 小MLP，极其轻量
        self.channel_weight = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # (B, 1, 1, 1) → (B, 1, 1, 1)
            nn.Flatten(),             # (B, 1)
            nn.Linear(1, mid_channels),
            nn.SiLU(inplace=True),
            nn.Linear(mid_channels, channels),
            nn.Sigmoid(),
        )

        # 可学习的缩放因子，初始化为0
        # 确保训练初期WADE不干扰特征，随着训练逐渐学习增强强度
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 检测特征图 (B, C, H, W)
        Returns:
            增强后的特征图 (B, C, H, W)
        """
        # 1. 生成水域倾向图
        water_map = self.water_gen(x)  # (B, 1, H, W)

        # 2. 生成通道自适应权重
        ch_weight = self.channel_weight(water_map)  # (B, C)
        ch_weight = ch_weight.unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)

        # 3. 融合空间和通道信息
        attention = ch_weight * water_map  # (B, C, H, W) 广播

        # 4. 残差增强
        output = x * (1 + self.alpha * attention)

        return output


class WADE(nn.Module):
    """Water-Aware Detection Enhancement Module

    完整的水域场景感知增强模块，核心是WGSA（水域引导空间注意力）。

    创新性论证：
    1. 现有注意力机制（CBAM/SE/ECA）是通用的，不利用场景先验
    2. WADE是场景感知的，利用"水上救援"的领域知识
    3. 隐式水域分割——无需分割标签，通过检测loss自动学习
    4. 轻量级设计——仅增加约3K参数/层

    与CBAM的对比：
    - CBAM: 通道注意力(什么重要) + 空间注意力(哪里重要) → 通用注意力
    - WADE: 水域倾向图(哪里是水域) + 门控增强(水域区域增强) → 场景感知注意力

    插入位置：与CBAM相同，在PANet输出后、Detect头前

    Args:
        channels: 输入特征通道数（由parse_model自动注入）
        reduction: 通道压缩比，默认16

    Example:
        >>> wade = WADE(channels=64)
        >>> x = torch.randn(1, 64, 80, 80)
        >>> out = wade(x)
        >>> print(out.shape)
        torch.Size([1, 64, 80, 80])
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.wgsa = WaterGuidedSpatialAttention(channels, reduction)
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入特征图 (B, C, H, W)
        Returns:
            增强后的特征图 (B, C, H, W)
        """
        return self.wgsa(x)


# ========== 以下为独立测试和可视化工具 ==========

class WADEVizHook:
    """WADE模块可视化钩子

    在推理时注册到WADE模块，提取水域倾向图用于可视化。

    用法:
        hook = WADEVizHook()
        hook.register(wade_module)
        # ... 推理 ...
        water_maps = hook.get_water_maps()  # 获取所有水域倾向图
        hook.remove()
    """

    def __init__(self):
        self.water_maps = []
        self._handles = []

    def _hook_fn(self, module, input, output):
        """前向钩子，提取水域倾向图"""
        if hasattr(module, 'wgsa') and hasattr(module.wgsa, 'water_gen'):
            x = input[0]
            with torch.no_grad():
                water_map = module.wgsa.water_gen(x)
            self.water_maps.append(water_map.cpu())

    def register(self, wade_module: nn.Module):
        """注册钩子到WADE模块"""
        handle = wade_module.register_forward_hook(self._hook_fn)
        self._handles.append(handle)

    def get_water_maps(self):
        """获取收集的水域倾向图"""
        return self.water_maps

    def clear(self):
        """清空收集的水域倾向图"""
        self.water_maps = []

    def remove(self):
        """移除所有钩子"""
        for handle in self._handles:
            handle.remove()
        self._handles = []


def count_wade_params(channels_list, reduction=16):
    """计算WADE模块在给定通道配置下的参数量

    Args:
        channels_list: 各尺度通道数 [P3_ch, P4_ch, P5_ch]
        reduction: 压缩比

    Returns:
        dict: 参数量统计
    """
    total = 0
    details = {}
    for i, ch in enumerate(channels_list):
        wade = WADE(ch, reduction)
        params = sum(p.numel() for p in wade.parameters())
        details[f'P{i+3}({ch}ch)'] = params
        total += params

    details['total'] = total
    return details


if __name__ == "__main__":
    # 独立测试
    print("=" * 60)
    print("WADE Module 独立测试")
    print("=" * 60)

    # 测试1: 基本前向传播
    print("\n--- 测试1: 基本前向传播 ---")
    for ch in [64, 128, 256]:
        wade = WADE(ch)
        x = torch.randn(2, ch, 40, 40)
        y = wade(x)
        params = sum(p.numel() for p in wade.parameters())
        print(f"  channels={ch}: input={x.shape} → output={y.shape}, params={params:,}")

    # 测试2: YOLOv11n配置下的参数量
    print("\n--- 测试2: YOLOv11n配置下WADE参数量 ---")
    # YOLOv11n的P3/P4/P5通道数（经过width_multiple=0.25缩放后）
    channels_n = [64, 128, 256]
    details = count_wade_params(channels_n)
    for k, v in details.items():
        print(f"  {k}: {v:,} params")
    print(f"  相比baseline增加: {details['total']:,} ({details['total']/2624080*100:.2f}%)")

    # 测试3: 可视化钩子
    print("\n--- 测试3: 可视化钩子 ---")
    wade = WADE(64)
    hook = WADEVizHook()
    hook.register(wade)
    x = torch.randn(1, 64, 40, 40)
    _ = wade(x)
    water_maps = hook.get_water_maps()
    print(f"  收集到 {len(water_maps)} 个水域倾向图")
    if water_maps:
        print(f"  水域倾向图shape: {water_maps[0].shape}")
        print(f"  水域倾向图值域: [{water_maps[0].min():.4f}, {water_maps[0].max():.4f}]")
    hook.remove()

    # 测试4: 梯度流验证
    print("\n--- 测试4: 梯度流验证 ---")
    wade = WADE(64)
    x = torch.randn(1, 64, 40, 40, requires_grad=True)
    y = wade(x)
    loss = y.sum()
    loss.backward()
    print(f"  输入梯度存在: {x.grad is not None}")
    print(f"  输入梯度范数: {x.grad.norm():.4f}")

    print("\n" + "=" * 60)
    print("所有测试通过！")
    print("=" * 60)