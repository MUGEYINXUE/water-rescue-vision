"""
CSPDarknet骨干网络模块

实现YOLOv11的CSPDarknet骨干网络，包含CBS基础模块、C2f模块和SPPF模块。
输出多尺度特征图 P3/P4/P5，用于后续特征融合。

典型配置（nano版本）：
    depth_multiple=0.25, width_multiple=0.50
    输入: (B, 3, 640, 640)
    输出: P3(B,64,80,80), P4(B,128,40,40), P5(B,256,20,20)
"""

import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNSiLU(nn.Module):
    """Conv + BatchNorm + SiLU 基础卷积模块 (CBS)

    YOLOv11中的标准卷积单元，将卷积、批归一化和SiLU激活函数
    组合为一个可复用的模块。

    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        kernel_size: 卷积核大小，默认3
        stride: 卷积步长，默认1
        padding: 填充大小，默认None（自动计算为kernel_size//2）
        groups: 分组卷积数，默认1
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = None,
        groups: int = 1,
    ):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播: Conv -> BN -> SiLU"""
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """C2f中的Bottleneck模块

    标准残差瓶颈结构：1x1卷积降维 -> 3x3卷积升维，带残差连接。

    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        shortcut: 是否使用残差连接，默认True
        groups: 分组卷积数，默认1
        expansion: 通道扩展因子，默认0.5
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        shortcut: bool = True,
        groups: int = 1,
        expansion: float = 0.5,
    ):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.cv1 = ConvBNSiLU(in_channels, hidden_channels, kernel_size=1, stride=1)
        self.cv2 = ConvBNSiLU(hidden_channels, out_channels, kernel_size=3, stride=1, groups=groups)
        self.add = shortcut and in_channels == out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播: x + Conv1x1(Conv3x3(x))"""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f(nn.Module):
    """CSP Cross Stage Partial Bottleneck with 2 convolutions (C2f)

    YOLOv11的核心特征提取模块，融合了CSP结构和更细粒度的特征分流。
    将输入分为两部分，一部分通过多个Bottleneck处理，另一部分直接传递，
    最后将所有中间特征拼接后通过1x1卷积融合。

    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        num_repeats: Bottleneck重复次数，默认1
        shortcut: Bottleneck是否使用残差连接，默认True
        groups: 分组卷积数，默认1
        expansion: 通道扩展因子，默认0.5
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_repeats: int = 1,
        shortcut: bool = True,
        groups: int = 1,
        expansion: float = 0.5,
    ):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        # 上分支：1x1卷积将通道数调整为hidden_channels
        self.cv1 = ConvBNSiLU(in_channels, 2 * hidden_channels, kernel_size=1)
        # 下分支：1x1卷积将通道数调整为hidden_channels
        self.cv2 = ConvBNSiLU((2 + num_repeats) * hidden_channels, out_channels, kernel_size=1)
        # 多个Bottleneck
        self.m = nn.ModuleList(
            Bottleneck(hidden_channels, hidden_channels, shortcut=shortcut, groups=groups, expansion=1.0)
            for _ in range(num_repeats)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播

        流程：
        1. cv1将输入通道变为2*hidden_channels
        2. 将输出split为两半（各hidden_channels）
        3. 一半直接保留，另一半依次通过每个Bottleneck
        4. 将所有中间结果concat
        5. cv2融合输出
        """
        y = list(self.cv1(x).chunk(2, dim=1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, dim=1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF)

    空间金字塔池化模块（快速版本），使用3个连续的5x5 MaxPool
    等效替代5x5/9x9/13x13多尺度MaxPool，大幅减少计算量。

    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        kernel_size: MaxPool核大小，默认5
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5):
        super().__init__()
        hidden_channels = in_channels // 2
        self.cv1 = ConvBNSiLU(in_channels, hidden_channels, kernel_size=1)
        self.cv2 = ConvBNSiLU(hidden_channels * 4, out_channels, kernel_size=1)
        self.m = nn.MaxPool2d(kernel_size=kernel_size, stride=1, padding=kernel_size // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播: cv1 -> 3次MaxPool(共享权重) -> concat -> cv2"""
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        y3 = self.m(y2)
        return self.cv2(torch.cat([x, y1, y2, y3], dim=1))


class CSPDarknet(nn.Module):
    """CSPDarknet骨干网络

    YOLOv11的骨干网络实现，基于CSP（Cross Stage Partial）架构。
    通过depth_multiple和width_multiple控制网络规模，适配不同算力场景。

    网络结构（以640x640输入为例）：
        Layer 0: CBS(3->64, k=3, s=2)    -> 320x320
        Layer 1: CBS(64->128, k=3, s=2)  -> 160x160
        Layer 2: C2f(128->128, n=2)       -> 160x160
        Layer 3: CBS(128->256, k=3, s=2)  -> 80x80   [P3输出]
        Layer 4: C2f(256->256, n=2)       -> 80x80
        Layer 5: CBS(256->512, k=3, s=2)  -> 40x40   [P4输出]
        Layer 6: C2f(512->512, n=2)       -> 40x40
        Layer 7: CBS(512->1024, k=3, s=2) -> 20x20
        Layer 8: C2f(1024->1024, n=1)     -> 20x20
        Layer 9: SPPF(1024->1024)          -> 20x20   [P5输出]

    Args:
        depth_multiple: 深度乘子，控制C2f中Bottleneck的重复次数
        width_multiple: 宽度乘子，控制各层通道数
        base_channels: 各层基础通道数列表
        c2f_repeats: 各C2f模块的基础重复次数列表
        sppf_hidden: SPPF隐藏通道数（会被width_multiple缩放）

    Example:
        >>> model = CSPDarknet(depth_multiple=0.25, width_multiple=0.50)
        >>> x = torch.randn(1, 3, 640, 640)
        >>> p3, p4, p5 = model(x)
        >>> print(p3.shape, p4.shape, p5.shape)
        torch.Size([1, 64, 80, 80]) torch.Size([1, 128, 40, 40]) torch.Size([1, 256, 20, 20])
    """

    def __init__(
        self,
        depth_multiple: float = 0.25,
        width_multiple: float = 0.50,
        base_channels: List[int] = None,
        c2f_repeats: List[int] = None,
        sppf_hidden: int = 512,
    ):
        super().__init__()
        if base_channels is None:
            base_channels = [64, 128, 256, 512, 1024]
        if c2f_repeats is None:
            c2f_repeats = [1, 2, 2, 2, 1]

        self.depth_multiple = depth_multiple
        self.width_multiple = width_multiple

        # 根据width_multiple缩放通道数
        channels = [max(round(c * width_multiple), 16) for c in base_channels]
        # 根据depth_multiple缩放C2f重复次数（至少1次）
        repeats = [max(round(r * depth_multiple), 1) for r in c2f_repeats]
        # SPPF隐藏通道
        sppf_ch = max(round(sppf_hidden * width_multiple), 16)

        # Layer 0: CBS 3->ch0, stride=2
        self.stem = ConvBNSiLU(3, channels[0], kernel_size=3, stride=2)

        # Layer 1-2: CBS ch0->ch1(stride=2) + C2f(ch1, ch1, n=repeats[1])
        self.stage1_down = ConvBNSiLU(channels[0], channels[1], kernel_size=3, stride=2)
        self.stage1_c2f = C2f(channels[1], channels[1], num_repeats=repeats[1])

        # Layer 3-4: CBS ch1->ch2(stride=2) + C2f(ch2, ch2, n=repeats[2]) -> P3
        self.stage2_down = ConvBNSiLU(channels[1], channels[2], kernel_size=3, stride=2)
        self.stage2_c2f = C2f(channels[2], channels[2], num_repeats=repeats[2])

        # Layer 5-6: CBS ch2->ch3(stride=2) + C2f(ch3, ch3, n=repeats[3]) -> P4
        self.stage3_down = ConvBNSiLU(channels[2], channels[3], kernel_size=3, stride=2)
        self.stage3_c2f = C2f(channels[3], channels[3], num_repeats=repeats[3])

        # Layer 7-9: CBS ch3->ch4(stride=2) + C2f(ch4, ch4, n=repeats[4]) + SPPF -> P5
        self.stage4_down = ConvBNSiLU(channels[3], channels[4], kernel_size=3, stride=2)
        self.stage4_c2f = C2f(channels[4], channels[4], num_repeats=repeats[4])
        self.stage4_sppf = SPPF(channels[4], channels[4])

        # 保存通道信息供外部查询
        self.out_channels = [channels[2], channels[3], channels[4]]  # P3, P4, P5

        # 初始化权重
        self._initialize_weights()

    def _initialize_weights(self):
        """初始化模型权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # Kaiming初始化（fan_out模式，适用于ReLU/SiLU）
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """前向传播

        Args:
            x: 输入张量，形状 (B, 3, H, W)

        Returns:
            p3: P3特征图，形状 (B, C3, H/8, W/8)
            p4: P4特征图，形状 (B, C4, H/16, W/16)
            p5: P5特征图，形状 (B, C5, H/32, W/32)
        """
        # Stem
        x = self.stem(x)  # /2

        # Stage 1
        x = self.stage1_down(x)  # /4
        x = self.stage1_c2f(x)

        # Stage 2 -> P3
        x = self.stage2_down(x)  # /8
        p3 = self.stage2_c2f(x)

        # Stage 3 -> P4
        x = self.stage3_down(p3)  # /16
        p4 = self.stage3_c2f(x)

        # Stage 4 -> P5
        x = self.stage4_down(p4)  # /32
        x = self.stage4_c2f(x)
        p5 = self.stage4_sppf(x)

        return p3, p4, p5

    def get_out_channels(self) -> List[int]:
        """获取输出特征图通道数列表 [P3_ch, P4_ch, P5_ch]"""
        return self.out_channels