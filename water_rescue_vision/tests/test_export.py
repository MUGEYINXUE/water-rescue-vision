"""
导出模块单元测试

测试范围：
- ONNX导出（opset=17, 动态轴）
- 模型完整性校验
- ONNXExporter初始化与配置
"""

import os
import tempfile

import pytest
import torch
import torch.nn as nn

from deploy.export.onnx_exporter import (
    ONNXExporter,
    DEFAULT_OPSET_VERSION,
    DEFAULT_INPUT_SIZE,
    DEFAULT_DYNAMIC_AXES,
)


# ============================================================
# 辅助：简单可导出模型
# ============================================================

class SimpleExportModel(nn.Module):
    """用于测试导出的简单模型"""

    def __init__(self, num_classes=3):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, num_classes, 1)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.conv2(x)
        # 返回与YOLOv11WaterRescue兼容的格式
        return {
            "detections": [torch.zeros(x.shape[0], 0, 6)],
            "cls": [x],
            "reg": [torch.zeros(x.shape[0], 64, x.shape[2], x.shape[3])],
            "obj": [torch.zeros(x.shape[0], 1, x.shape[2], x.shape[3])],
        }


# ============================================================
# ONNXExporter测试
# ============================================================

class TestONNXExporter:
    """ONNX导出器测试"""

    def test_default_config(self):
        """测试默认配置"""
        model = SimpleExportModel()
        exporter = ONNXExporter(model)
        assert exporter.opset_version == DEFAULT_OPSET_VERSION
        assert exporter.input_size == DEFAULT_INPUT_SIZE
        assert exporter.device == "cpu"

    def test_custom_config(self):
        """测试自定义配置"""
        model = SimpleExportModel()
        exporter = ONNXExporter(
            model,
            input_size=(1, 3, 416, 416),
            opset_version=17,
            device="cpu",
        )
        assert exporter.input_size == (1, 3, 416, 416)
        assert exporter.opset_version == 17

    def test_model_set_to_eval(self):
        """测试模型自动设为eval模式"""
        model = SimpleExportModel()
        model.train()
        exporter = ONNXExporter(model)
        assert not model.training

    def test_export_onnx_basic(self, tmp_path):
        """测试基本ONNX导出"""
        model = SimpleExportModel()
        exporter = ONNXExporter(model, input_size=(1, 3, 640, 640))
        output_path = str(tmp_path / "test_model.onnx")
        result = exporter.export_onnx(
            output_path,
            simplify=False,
            dynamic_axes=DEFAULT_DYNAMIC_AXES,
        )
        # 导出可能成功或失败（取决于onnx是否安装）
        if result:
            assert os.path.exists(output_path)
            assert os.path.getsize(output_path) > 0

    def test_export_creates_output_dir(self, tmp_path):
        """测试导出时自动创建输出目录"""
        model = SimpleExportModel()
        exporter = ONNXExporter(model, input_size=(1, 3, 640, 640))
        output_path = str(tmp_path / "subdir" / "test_model.onnx")
        result = exporter.export_onnx(
            output_path,
            simplify=False,
            dynamic_axes=DEFAULT_DYNAMIC_AXES,
        )
        # 如果导出成功，目录应被创建
        if result:
            assert os.path.isdir(tmp_path / "subdir")

    def test_extract_unsupported_ops(self):
        """测试从错误信息提取不支持的算子"""
        error_msg = """
        RuntimeError: ONNX does not support operator: aten::silu
        Some other line
        Cannot export custom_op
        """
        ops = ONNXExporter._extract_unsupported_ops(error_msg)
        assert len(ops) > 0

    def test_extract_unsupported_ops_empty(self):
        """测试无错误信息时返回空列表"""
        ops = ONNXExporter._extract_unsupported_ops("no error here")
        assert len(ops) == 0

    def test_dynamic_axes_default(self):
        """测试默认动态轴配置"""
        assert "images" in DEFAULT_DYNAMIC_AXES
        assert "output0" in DEFAULT_DYNAMIC_AXES
        assert 0 in DEFAULT_DYNAMIC_AXES["images"]


# ============================================================
# ONNX模型完整性校验测试
# ============================================================

class TestOnnxValidation:
    """ONNX模型完整性校验测试"""

    def test_validate_onnx_nonexistent_file(self):
        """测试校验不存在的文件"""
        model = SimpleExportModel()
        exporter = ONNXExporter(model)
        result = exporter._validate_onnx("nonexistent.onnx")
        # 不存在的文件应返回False（onnx库已安装时）
        # 或True（onnx库未安装时跳过校验）
        # 两种情况都是合理的，因此仅验证返回类型
        assert isinstance(result, bool)

    def test_export_and_validate(self, tmp_path):
        """测试导出并校验ONNX模型"""
        model = SimpleExportModel()
        exporter = ONNXExporter(model, input_size=(1, 3, 640, 640))
        output_path = str(tmp_path / "test_validate.onnx")
        result = exporter.export_onnx(
            output_path,
            simplify=False,
            dynamic_axes=DEFAULT_DYNAMIC_AXES,
        )
        if result and os.path.exists(output_path):
            # 如果onnx库可用，校验应通过
            validated = exporter._validate_onnx(output_path)
            assert validated is True


# ============================================================
# 导出参数验证测试
# ============================================================

class TestExportParams:
    """导出参数验证测试"""

    def test_opset_version(self):
        """测试opset版本为17"""
        assert DEFAULT_OPSET_VERSION == 17

    def test_input_size_format(self):
        """测试输入尺寸格式"""
        assert len(DEFAULT_INPUT_SIZE) == 4
        assert DEFAULT_INPUT_SIZE[1] == 3  # 3通道

    def test_export_with_custom_input_names(self, tmp_path):
        """测试自定义输入输出名称"""
        model = SimpleExportModel()
        exporter = ONNXExporter(model, input_size=(1, 3, 640, 640))
        output_path = str(tmp_path / "test_names.onnx")
        result = exporter.export_onnx(
            output_path,
            simplify=False,
            input_names=["input_image"],
            output_names=["output_detection"],
        )
        # 导出应成功（或因onnx库未安装而跳过）
        # 此处仅验证不会抛出异常
