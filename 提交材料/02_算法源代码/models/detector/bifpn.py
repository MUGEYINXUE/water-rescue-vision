"""
BiFPN多尺度特征融合模块

实现EfficientDet中的双向特征金字塔网络（BiFPN），
通过自顶向下和自底向上两条路径实现高效的多尺度特征融合，
并使用快速归一化加权融合替代简单的相加操作。

核心公式: O = Σ(w_i / (Σ(w_j) + ε)) · I_i, ε=10⁻⁴
"""

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedFusion(nn.Module):
    """快速归一化加权融合模块

    对多个输入特征图进行可学习权重的加权融合。
    使用快速归一化确保权重和为1，避免softmax的计算开销。

    公式: O = Σ(w_i / (Σ(w_j) + ε)) · I_i

    Args:
        num_inputs: 参与融合的输入数量
        epsilon: 防止除零的小常数，默认1e-4
        init_method: 权重初始化方法，'ones'或'random'，默认'ones'
    """

    def __init__(self, num_inputs: int, epsilon: float = 1e-4, init_method: str = "ones"):
        super().__init__()
        self.epsilon = epsilon
        # 可学习标量权重，每个输入对应一个
        self.weights = nn.Parameter(
            torch.ones(num_inputs) if init_method == "ones" else torch.randn(num_inputs)
        )

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        """前向传播：快速归一化加权融合

        Args:
            inputs: 输入特征图列表，每个形状 (B, C, H, W)

        Returns:
            融合后的特征图，形状 (B, C, H, W)
        """
        # 确保权重非负（使用ReLU约束）
        w = F.relu(self.weights)

        # 快速归一化: w_i / (sum(w_j) + eps)
        w_sum = torch.sum(w) + self.epsilon
        norm_w = w / w_sum

        # 加权求和
        result = torch.zeros_like(inputs[0])
        for i, inp in enumerate(inputs):
            result = result + norm_w[i] * inp

        return result


class BiFPNLayer(nn.Module):
    """单层BiFPN

    实现一次自顶向下和自底向上的特征融合过程。

    自顶向下路径（Top-Down）:
        P5_td = Conv(P5)
        P4_td = Conv(WeightedFusion(Upsample(P5_td), Conv_1x1(P4)))
        P3_td = Conv(WeightedFusion(Upsample(P4_td), Conv_1x1(P3)))

    自底向上路径（Bottom-Up）:
        P3_out = P3_td  (直通)
        P4_out = Conv(WeightedFusion(P4_td, Downsample(P3_out)))
        P5_out = Conv(WeightedFusion(P5_td, Downsample(P4_out)))

    Args:
        channels: 统一的通道数
        epsilon: 加权融合的epsilon，默认1e-4
    """

    def __init__(self, channels: int, epsilon: float = 1e-4):
        super().__init__()
        self.channels = channels
        self.epsilon = epsilon

        # === 自顶向下路径 ===
        # P5 -> P5_td (1x1卷积调整通道)
        self.td_p5_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

        # P4_td = WeightedFusion(Up(P5_td), Conv1x1(P4))
        self.td_p4_fusion = WeightedFusion(2, epsilon)
        self.td_p4_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

        # P3_td = WeightedFusion(Up(P4_td), Conv1x1(P3))
        self.td_p3_fusion = WeightedFusion(2, epsilon)
        self.td_p3_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

        # === 自底向上路径 ===
        # P4_out = WeightedFusion(P4_td, Down(P3_out))
        self.bu_p4_fusion = WeightedFusion(2, epsilon)
        self.bu_p4_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

        # P5_out = WeightedFusion(P5_td, Down(P4_out))
        self.bu_p5_fusion = WeightedFusion(2, epsilon)
        self.bu_p5_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )

    def forward(
        self, p3: torch.Tensor, p4: torch.Tensor, p5: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """前向传播

        Args:
            p3: P3特征图，形状 (B, C, H/8, W/8)
            p4: P4特征图，形状 (B, C, H/16, W/16)
            p5: P5特征图，形状 (B, C, H/32, W/32)

        Returns:
            p3_out: 融合后的P3，形状 (B, C, H/8, W/8)
            p4_out: 融合后的P4，形状 (B, C, H/16, W/16)
            p5_out: 融合后的P5，形状 (B, C, H/32, W/32)
        """
        # --- 自顶向下路径 ---
        p5_td = self.td_p5_conv(p5)

        p5_td_up = F.interpolate(p5_td, size=p4.shape[2:], mode="nearest")
        p4_td = self.td_p4_conv(self.td_p4_fusion([p5_td_up, p4]))

        p4_td_up = F.interpolate(p4_td, size=p3.shape[2:], mode="nearest")
        p3_td = self.td_p3_conv(self.td_p3_fusion([p4_td_up, p3]))

        # --- 自底向上路径 ---
        p3_out = p3_td  # P3直通

        p3_out_down = F.max_pool2d(p3_out, kernel_size=2, stride=2)
        p4_out = self.bu_p4_conv(self.bu_p4_fusion([p4_td, p3_out_down]))

        p4_out_down = F.max_pool2d(p4_out, kernel_size=2, stride=2)
        p5_out = self.bu_p5_conv(self.bu_p5_fusion([p5_td, p4_out_down]))

        return p3_out, p4_out, p5_out


class BiFPN(nn.Module):
    """双向特征金字塔网络（BiFPN）

    堆叠多层BiFPN实现更丰富的多尺度特征融合。
    首先将不同通道的P3/P4/P5统一到out_channels，
    然后经过num_layers层BiFPN处理。

    Args:
        in_channels_list: 输入特征图通道数列表 [P3_ch, P4_ch, P5_ch]
        out_channels: 统一输出通道数，默认256
        num_layers: BiFPN堆叠层数，默认2
        epsilon: 加权融合的epsilon，默认1e-4

    Example:
        >>> bifpn = BiFPN(in_channels_list=[64, 128, 256], out_channels=256, num_layers=2)
        >>> p3 = torch.randn(1, 64, 80, 80)
        >>> p4 = torch.randn(1, 128, 40, 40)
        >>> p5 = torch.randn(1, 256, 20, 20)
        >>> out = bifpn(p3, p4, p5)
        >>> print(out[0].shape, out[1].shape, out[2].shape)
        torch.Size([1, 256, 80, 80]) torch.Size([1, 256, 40, 40]) torch.Size([1, 256, 20, 20])
    """

    def __init__(
        self,
        in_channels_list: List[int],
        out_channels: int = 256,
        num_layers: int = 2,
        epsilon: float = 1e-4,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.num_layers = num_layers

        # 1x1卷积将不同通道的输入统一到out_channels
        self.p3_conv = nn.Sequential(
            nn.Conv2d(in_channels_list[0], out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )
        self.p4_conv = nn.Sequential(
            nn.Conv2d(in_channels_list[1], out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )
        self.p5_conv = nn.Sequential(
            nn.Conv2d(in_channels_list[2], out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )

        # 堆叠BiFPN层
        self.bifpn_layers = nn.ModuleList(
            [BiFPNLayer(out_channels, epsilon) for _ in range(num_layers)]
        )

    def forward(
        self, p3: torch.Tensor, p4: torch.Tensor, p5: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """前向传播

        Args:
            p3: P3特征图，形状 (B, C3, H/8, W/8)
            p4: P4特征图，形状 (B, C4, H/16, W/16)
            p5: P5特征图，形状 (B, C5, H/32, W/32)

        Returns:
            p3_out: 融合后的P3，形状 (B, out_channels, H/8, W/8)
            p4_out: 融合后的P4，形状 (B, out_channels, H/16, W/16)
            p5_out: 融合后的P5，形状 (B, out_channels, H/32, W/32)
        """
        # 统一通道数
        p3 = self.p3_conv(p3)
        p4 = self.p4_conv(p4)
        p5 = self.p5_conv(p5)

        # 逐层BiFPN
        for layer in self.bifpn_layers:
            p3, p4, p5 = layer(p3, p4, p5)

        return p3, p4, p5

    def get_out_channels(self) -> int:
        """获取输出通道数"""
        return self.out_channels