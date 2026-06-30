"""
解耦检测头模块

实现YOLOv11改进的解耦检测头（Decoupled Head），
将分类、回归和目标性三个任务解耦为独立分支，
避免特征竞争，提升检测精度。

分类分支: Conv 3×3(256ch)→Conv 3×3(256ch)→Conv 1×1→cls_pred(NUM_CLASSES)
回归分支: Conv 3×3(256ch)→Conv 3×3(256ch)→Conv 1×1→reg_pred(4: ltrb)
目标性分支: Conv 1×1→obj_pred(1)
"""

from typing import Tuple

import torch
import torch.nn as nn

from .backbone import ConvBNSiLU


class DecoupledHead(nn.Module):
    """解耦检测头

    对每个尺度特征图分别进行分类、回归和目标性预测。
    分类和回归分支各包含2层3x3卷积提取特征，再通过1x1卷积输出预测。
    目标性分支使用轻量1x1卷积。

    Args:
        in_channels: 输入特征图通道数
        num_classes: 检测类别数，默认3
        hidden_channels: 中间隐藏通道数，默认256
        reg_channels: 回归输出维度（ltrb），默认4
        dfl_bins: DFL（Distribution Focal Loss）的bin数，默认16

    Example:
        >>> head = DecoupledHead(in_channels=256, num_classes=3)
        >>> x = torch.randn(1, 256, 80, 80)
        >>> cls, reg, obj = head(x)
        >>> print(cls.shape, reg.shape, obj.shape)
        torch.Size([1, 3, 80, 80]) torch.Size([1, 64, 80, 80]) torch.Size([1, 1, 80, 80])
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 3,
        hidden_channels: int = 256,
        reg_channels: int = 4,
        dfl_bins: int = 16,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.reg_channels = reg_channels
        self.dfl_bins = dfl_bins

        # === 分类分支 ===
        # Conv 3×3(256ch) → Conv 3×3(256ch) → Conv 1×1 → cls_pred(NUM_CLASSES)
        self.cls_branch = nn.Sequential(
            ConvBNSiLU(in_channels, hidden_channels, kernel_size=3, stride=1),
            ConvBNSiLU(hidden_channels, hidden_channels, kernel_size=3, stride=1),
            nn.Conv2d(hidden_channels, num_classes, kernel_size=1),
        )

        # === 回归分支 ===
        # Conv 3×3(256ch) → Conv 3×3(256ch) → Conv 1×1 → reg_pred(4*16: DFL)
        self.reg_branch = nn.Sequential(
            ConvBNSiLU(in_channels, hidden_channels, kernel_size=3, stride=1),
            ConvBNSiLU(hidden_channels, hidden_channels, kernel_size=3, stride=1),
            nn.Conv2d(hidden_channels, reg_channels * dfl_bins, kernel_size=1),
        )

        # === 目标性分支 ===
        # Conv 1×1 → obj_pred(1)
        self.obj_branch = nn.Conv2d(in_channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """前向传播

        Args:
            x: 输入特征图，形状 (B, C, H, W)

        Returns:
            cls_pred: 分类预测，形状 (B, num_classes, H, W)
            reg_pred: 回归预测（DFL格式），形状 (B, reg_channels*dfl_bins, H, W)
            obj_pred: 目标性预测，形状 (B, 1, H, W)
        """
        cls_pred = self.cls_branch(x)
        reg_pred = self.reg_branch(x)
        obj_pred = self.obj_branch(x)
        return cls_pred, reg_pred, obj_pred


class MultiScaleHead(nn.Module):
    """多尺度解耦检测头

    对P3/P4/P5三个尺度的特征图分别应用DecoupledHead，
    汇总所有尺度的预测结果。

    Args:
        in_channels: 输入特征图通道数（BiFPN输出统一通道数）
        num_classes: 检测类别数
        hidden_channels: 中间隐藏通道数
        reg_channels: 回归输出维度
        dfl_bins: DFL的bin数

    Example:
        >>> head = MultiScaleHead(in_channels=256, num_classes=3)
        >>> p3 = torch.randn(1, 256, 80, 80)
        >>> p4 = torch.randn(1, 256, 40, 40)
        >>> p5 = torch.randn(1, 256, 20, 20)
        >>> outputs = head([p3, p4, p5])
        >>> for k, v in outputs.items():
        ...     print(k, [t.shape for t in v])
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 3,
        hidden_channels: int = 256,
        reg_channels: int = 4,
        dfl_bins: int = 16,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.reg_channels = reg_channels
        self.dfl_bins = dfl_bins

        # 三个尺度共享相同结构的检测头（但不共享权重）
        self.head_p3 = DecoupledHead(
            in_channels=in_channels,
            num_classes=num_classes,
            hidden_channels=hidden_channels,
            reg_channels=reg_channels,
            dfl_bins=dfl_bins,
        )
        self.head_p4 = DecoupledHead(
            in_channels=in_channels,
            num_classes=num_classes,
            hidden_channels=hidden_channels,
            reg_channels=reg_channels,
            dfl_bins=dfl_bins,
        )
        self.head_p5 = DecoupledHead(
            in_channels=in_channels,
            num_classes=num_classes,
            hidden_channels=hidden_channels,
            reg_channels=reg_channels,
            dfl_bins=dfl_bins,
        )

    def forward(
        self, features: list
    ) -> dict:
        """前向传播

        Args:
            features: [p3, p4, p5] 三个尺度的特征图

        Returns:
            字典，包含：
            - 'cls': 分类预测列表，每个 (B, num_classes, H_i, W_i)
            - 'reg': 回归预测列表，每个 (B, reg_channels*dfl_bins, H_i, W_i)
            - 'obj': 目标性预测列表，每个 (B, 1, H_i, W_i)
        """
        p3, p4, p5 = features

        cls_p3, reg_p3, obj_p3 = self.head_p3(p3)
        cls_p4, reg_p4, obj_p4 = self.head_p4(p4)
        cls_p5, reg_p5, obj_p5 = self.head_p5(p5)

        return {
            "cls": [cls_p3, cls_p4, cls_p5],
            "reg": [reg_p3, reg_p4, reg_p5],
            "obj": [obj_p3, obj_p4, obj_p5],
        }