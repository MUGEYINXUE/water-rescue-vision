"""
Water Rescue Vision - 知识蒸馏模块

实现教师-学生模型的知识蒸馏训练。
"""

from .knowledge_distiller import KnowledgeDistiller, FeatureDistillationLoss, ResponseDistillationLoss

__all__ = [
    "KnowledgeDistiller",
    "FeatureDistillationLoss",
    "ResponseDistillationLoss",
]