"""
Water Rescue Vision - INT8量化模块

实现PyTorch原生INT8训练后量化。
"""

from .int8_quantizer import INT8Quantizer

__all__ = ["INT8Quantizer"]