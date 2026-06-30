"""
Water Rescue Vision - 通道剪枝模块

实现基于BN层γ参数的结构化通道剪枝。
"""

from .channel_pruner import ChannelPruner

__all__ = ["ChannelPruner"]