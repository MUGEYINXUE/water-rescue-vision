"""
CBAM注意力模块

实现CBAM（Convolutional Block Attention Module），
结合通道注意力和空间注意力，增强模型对关键特征的关注能力。

通道注意力: MaxPool+AvgPool→共享MLP(FC→ReLU→FC)→Sigmoid，输出 Mc∈R^{C×1×1}
空间注意力: MaxPool(channel)+AvgPool(channel)→Conv7×7→Sigmoid，输出 Ms∈R^{1×H×W}

插入位置：BiFPN融合输出后、检测头输入前
"""

from typing import Optional

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """通道注意力模块

    通过全局最大池化和全局平均池化捕获通道维度的统计信息，
    然后通过共享MLP生成通道注意力权重。

    输出: Mc ∈ R^{C×1×1}

    Args:
        channels: 输入通道数
        reduction_ratio: 通道压缩比，默认16
    """

    def __init__(self, channels: int, reduction_ratio: int = 16):
        super().__init__()
        mid_channels = max(channels // reduction_ratio, 1)

        # 共享MLP: FC→ReLU→FC
        self.mlp = nn.Sequential(
            nn.Linear(channels, mid_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, channels, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播

        Args:
            x: 输入特征图，形状 (B, C, H, W)

        Returns:
            通道注意力权重，形状 (B, C, 1, 1)
        """
        b, c, _, _ = x.shape

        # 全局最大池化和平均池化
        max_pool = _adaptive_pool2d(x, "max")  # (B, C, 1, 1)
        avg_pool = _adaptive_pool2d(x, "avg")  # (B, C, 1, 1)

        # 展平后通过共享MLP
        max_out = self.mlp(max_pool.view(b, c))  # (B, C)
        avg_out = self.mlp(avg_pool.view(b, c))  # (B, C)

        # 相加后Sigmoid
        attention = torch.sigmoid(max_out + avg_out).view(b, c, 1, 1)
        return attention


def _adaptive_pool2d(x: torch.Tensor, pool_type: str) -> torch.Tensor:
    """内部辅助函数：执行自适应池化

    根据pool_type选择最大池化或平均池化。

    Args:
        x: 输入张量 (B, C, H, W)
        pool_type: 'max' 或 'avg'

    Returns:
        池化结果 (B, C, 1, 1)
    """
    if pool_type == "max":
        return torch.nn.functional.adaptive_max_pool2d(x, 1)
    else:
        return torch.nn.functional.adaptive_avg_pool2d(x, 1)


class SpatialAttention(nn.Module):
    """空间注意力模块

    沿通道维度进行最大池化和平均池化，拼接后通过7x7卷积
    生成空间注意力权重，突出重要区域。

    输出: Ms ∈ R^{1×H×W}

    Args:
        kernel_size: 空间注意力卷积核大小，默认7
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播

        Args:
            x: 输入特征图，形状 (B, C, H, W)

        Returns:
            空间注意力权重，形状 (B, 1, H, W)
        """
        # 沿通道维度的最大池化和平均池化
        max_pool = torch.max(x, dim=1, keepdim=True)[0]  # (B, 1, H, W)
        avg_pool = torch.mean(x, dim=1, keepdim=True)  # (B, 1, H, W)

        # 拼接后7x7卷积
        concat = torch.cat([max_pool, avg_pool], dim=1)  # (B, 2, H, W)
        attention = torch.sigmoid(self.bn(self.conv(concat)))  # (B, 1, H, W)
        return attention


class CBAM(nn.Module):
    """CBAM注意力模块（Convolutional Block Attention Module）

    结合通道注意力和空间注意力，按顺序施加于输入特征图。
    通道注意力关注"什么"特征重要，空间注意力关注"哪里"重要。

    流程: x → x * Mc(x) → x * Ms(x * Mc(x)) → output

    Args:
        channels: 输入通道数
        reduction_ratio: 通道注意力的压缩比，默认16
        spatial_kernel_size: 空间注意力的卷积核大小，默认7

    Example:
        >>> cbam = CBAM(channels=256, reduction_ratio=16, spatial_kernel_size=7)
        >>> x = torch.randn(1, 256, 80, 80)
        >>> out = cbam(x)
        >>> print(out.shape)
        torch.Size([1, 256, 80, 80])
    """

    def __init__(
        self,
        channels: int,
        reduction_ratio: int = 16,
        spatial_kernel_size: int = 7,
    ):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction_ratio)
        self.spatial_attention = SpatialAttention(spatial_kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播

        Args:
            x: 输入特征图，形状 (B, C, H, W)

        Returns:
            注意力增强后的特征图，形状 (B, C, H, W)
        """
        # 通道注意力
        ca = self.channel_attention(x)
        x = x * ca

        # 空间注意力
        sa = self.spatial_attention(x)
        x = x * sa

        return x