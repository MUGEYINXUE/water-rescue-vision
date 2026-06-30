"""
ONNX模型导出模块

将PyTorch模型导出为ONNX格式，支持：
- torch.onnx.export 导出（opset_version=17, 动态batch轴）
- onnx-simplifier 计算图优化
- ONNX模型完整性校验（onnx.checker）
- 不支持算子名称记录

典型用法:
    >>> from water_rescue_vision.models.detector.yolo_v11 import YOLOv11WaterRescue
    >>> model = YOLOv11WaterRescue()
    >>> exporter = ONNXExporter(model)
    >>> exporter.export_onnx("model.onnx")
"""

import logging
import os
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# 默认导出参数
DEFAULT_OPSET_VERSION = 17
DEFAULT_INPUT_SIZE = (1, 3, 640, 640)
DEFAULT_DYNAMIC_AXES = {
    "images": {0: "batch"},
    "output0": {0: "batch"},
}


class ONNXExporter:
    """ONNX模型导出器

    将PyTorch nn.Module导出为ONNX格式，支持动态batch size和
    onnx-simplifier计算图优化。

    Args:
        model: PyTorch模型（需已加载权重并设置为eval模式）
        input_size: 模型输入尺寸，默认 (1, 3, 640, 640)
        opset_version: ONNX opset版本，默认17
        device: 导出设备，默认"cpu"

    Example:
        >>> model = YOLOv11WaterRescue()
        >>> model.eval()
        >>> exporter = ONNXExporter(model)
        >>> exporter.export_onnx("model.onnx", simplify=True)
    """

    def __init__(
        self,
        model: nn.Module,
        input_size: Tuple[int, ...] = DEFAULT_INPUT_SIZE,
        opset_version: int = DEFAULT_OPSET_VERSION,
        device: str = "cpu",
    ) -> None:
        self.model = model
        self.input_size = input_size
        self.opset_version = opset_version
        self.device = device

        # 确保模型处于评估模式
        self.model.eval()

    def export_onnx(
        self,
        output_path: str,
        simplify: bool = True,
        dynamic_axes: Optional[dict] = None,
        input_names: Optional[List[str]] = None,
        output_names: Optional[List[str]] = None,
        verbose: bool = False,
    ) -> bool:
        """导出模型为ONNX格式

        使用torch.onnx.export将PyTorch模型导出为ONNX格式，
        支持动态batch轴和onnx-simplifier优化。

        Args:
            output_path: ONNX文件输出路径
            simplify: 是否使用onnx-simplifier优化计算图，默认True
            dynamic_axes: 动态轴配置，默认支持batch维度动态
            input_names: 输入节点名称列表
            output_names: 输出节点名称列表
            verbose: 是否打印导出详情

        Returns:
            导出成功返回True，失败返回False
        """
        if dynamic_axes is None:
            dynamic_axes = DEFAULT_DYNAMIC_AXES
        if input_names is None:
            input_names = ["images"]
        if output_names is None:
            output_names = ["output0"]

        # 确保输出目录存在
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        # 创建虚拟输入
        dummy_input = torch.randn(*self.input_size, device=self.device)

        logger.info(
            "开始ONNX导出: opset=%d, input_size=%s, dynamic_axes=%s",
            self.opset_version, self.input_size, dynamic_axes,
        )

        try:
            # 移动模型到指定设备
            self.model.to(self.device)

            with torch.no_grad():
                torch.onnx.export(
                    self.model,
                    dummy_input,
                    output_path,
                    opset_version=self.opset_version,
                    input_names=input_names,
                    output_names=output_names,
                    dynamic_axes=dynamic_axes,
                    verbose=verbose,
                    do_constant_folding=True,
                )

            logger.info("ONNX导出成功: %s", output_path)

        except Exception as e:
            unsupported_ops = self._extract_unsupported_ops(str(e))
            if unsupported_ops:
                logger.error(
                    "ONNX导出失败，不支持的算子: %s",
                    ", ".join(unsupported_ops),
                )
            else:
                logger.error("ONNX导出失败: %s", e)
            return False

        # ONNX模型完整性校验
        if not self._validate_onnx(output_path):
            logger.error("ONNX模型完整性校验失败: %s", output_path)
            return False

        # onnx-simplifier优化
        if simplify:
            simplified_path = output_path.replace(".onnx", "_simplified.onnx")
            if self._simplify_onnx(output_path, simplified_path):
                # 用简化后的文件替换原文件
                try:
                    import shutil
                    shutil.move(simplified_path, output_path)
                    logger.info("已用简化后的ONNX模型替换原文件: %s", output_path)
                except Exception as e:
                    logger.warning("替换ONNX文件失败: %s，保留简化文件: %s", e, simplified_path)
            else:
                logger.warning("ONNX简化失败，保留未简化的模型: %s", output_path)

        return True

    def _validate_onnx(self, onnx_path: str) -> bool:
        """校验ONNX模型完整性

        使用onnx.checker验证模型格式是否正确。

        Args:
            onnx_path: ONNX文件路径

        Returns:
            校验通过返回True，失败返回False
        """
        try:
            import onnx
            onnx_model = onnx.load(onnx_path)
            onnx.checker.check_model(onnx_model)
            logger.info("ONNX模型完整性校验通过: %s", onnx_path)

            # 打印模型基本信息
            logger.info(
                "ONNX模型信息: opset=%d, ir_version=%d",
                onnx_model.opset_import[0].version,
                onnx_model.ir_version,
            )
            for inp in onnx_model.graph.input:
                shape = [d.dim_value or d.dim_param for d in inp.type.tensor_type.shape.dim]
                logger.info("  输入: %s, shape=%s", inp.name, shape)
            for out in onnx_model.graph.output:
                shape = [d.dim_value or d.dim_param for d in out.type.tensor_type.shape.dim]
                logger.info("  输出: %s, shape=%s", out.name, shape)

            return True

        except ImportError:
            logger.warning("onnx库未安装，跳过模型完整性校验")
            return True
        except Exception as e:
            logger.error("ONNX模型完整性校验失败: %s", e)
            return False

    def _simplify_onnx(self, input_path: str, output_path: str) -> bool:
        """使用onnx-simplifier优化ONNX计算图

        Args:
            input_path: 输入ONNX文件路径
            output_path: 输出简化后的ONNX文件路径

        Returns:
            简化成功返回True，失败返回False
        """
        try:
            import onnx
            from onnxsim import simplify as onnx_simplify

            onnx_model = onnx.load(input_path)

            # 构建输入shape用于simplify
            input_shapes = {}
            for inp in onnx_model.graph.input:
                shape = []
                for d in inp.type.tensor_type.shape.dim:
                    if d.dim_value > 0:
                        shape.append(d.dim_value)
                    else:
                        shape.append(self.input_size[0] if len(shape) == 0 else 1)
                input_shapes[inp.name] = shape

            simplified_model, check = onnx_simplify(
                onnx_model,
                input_shapes=input_shapes,
                dynamic_input_shape=True,
            )

            if check:
                onnx.save(simplified_model, output_path)
                logger.info("ONNX计算图简化成功: %s", output_path)
                return True
            else:
                logger.warning("ONNX计算图简化后校验失败，保留原始模型")
                return False

        except ImportError:
            logger.warning("onnx-simplifier未安装，跳过计算图优化。安装: pip install onnxsim")
            return False
        except Exception as e:
            logger.error("ONNX计算图简化失败: %s", e)
            return False

    @staticmethod
    def _extract_unsupported_ops(error_msg: str) -> List[str]:
        """从错误信息中提取不支持的算子名称

        Args:
            error_msg: torch.onnx.export的错误信息

        Returns:
            不支持的算子名称列表
        """
        unsupported = []
        # 常见的不支持算子错误格式
        keywords = [
            "Unsupported operator:",
            "not supported",
            "Cannot export",
            "ONNX does not support",
        ]
        for line in error_msg.split("\n"):
            for kw in keywords:
                if kw in line:
                    # 尝试提取算子名称
                    parts = line.split(kw)
                    if len(parts) > 1:
                        op_name = parts[1].strip().strip(":'\"")
                        if op_name and op_name not in unsupported:
                            unsupported.append(op_name)
        return unsupported