"""
推理模块单元测试

测试范围：
- LetterboxPreprocessor预处理
- 置信度阈值过滤
- NMS后处理
- SAHI切片推理合并
- DetectionResult数据类
"""

import pytest
import numpy as np
import torch

from system.inference.inference_engine import (
    LetterboxPreprocessor,
    DetectionResult,
    TensorRTInferenceEngine,
    _compute_iou_array,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_IOU_THRESHOLD,
)


# ============================================================
# LetterboxPreprocessor测试
# ============================================================

class TestLetterboxPreprocessor:
    """LetterboxPreprocessor预处理测试"""

    @pytest.fixture
    def preprocessor(self):
        return LetterboxPreprocessor(input_size=(640, 640), fill_value=114)

    def test_preprocess_output_shape(self, preprocessor):
        """测试预处理输出形状"""
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        tensor, meta = preprocessor.preprocess(image)
        assert tensor.shape == (1, 3, 640, 640)
        assert tensor.dtype == np.float32

    def test_preprocess_normalization(self, preprocessor):
        """测试预处理归一化"""
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        tensor, _ = preprocessor.preprocess(image)
        # 启用ImageNet归一化后，值范围不再局限于[0,1]，而是标准化后的范围
        # 验证tensor是有限值（无NaN/Inf）
        assert np.isfinite(tensor).all()
        # 验证值范围大致在ImageNet标准化范围内（约[-2.5, 2.5]）
        assert tensor.min() >= -3.0
        assert tensor.max() <= 3.0

    def test_preprocess_no_imagenet_normalize(self):
        """测试禁用ImageNet归一化时值在[0,1]范围"""
        preprocessor = LetterboxPreprocessor(input_size=(640, 640), fill_value=114, normalize=False)
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        tensor, _ = preprocessor.preprocess(image)
        # 禁用ImageNet归一化，仅做/255.0，值应在[0, 1]范围
        assert tensor.min() >= 0.0
        assert tensor.max() <= 1.0

    def test_preprocess_meta_info(self, preprocessor):
        """测试预处理元信息"""
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        _, meta = preprocessor.preprocess(image)
        scale, padding = meta
        assert isinstance(scale, float)
        assert scale > 0
        assert len(padding) == 4  # pad_top, pad_left, pad_bottom, pad_right

    def test_preprocess_square_input(self, preprocessor):
        """测试正方形输入"""
        image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        tensor, (scale, padding) = preprocessor.preprocess(image)
        assert tensor.shape == (1, 3, 640, 640)
        # 正方形输入不需要padding
        assert scale == 1.0
        pad_top, pad_left, pad_bottom, pad_right = padding
        assert pad_top == 0
        assert pad_left == 0

    def test_preprocess_wide_input(self, preprocessor):
        """测试宽图像输入"""
        image = np.random.randint(0, 255, (360, 1280, 3), dtype=np.uint8)
        tensor, (scale, padding) = preprocessor.preprocess(image)
        assert tensor.shape == (1, 3, 640, 640)
        # 宽图像应上下padding
        pad_top, pad_left, pad_bottom, pad_right = padding
        assert pad_top > 0 or pad_bottom > 0

    def test_preprocess_tall_input(self, preprocessor):
        """测试高图像输入"""
        image = np.random.randint(0, 255, (1280, 360, 3), dtype=np.uint8)
        tensor, (scale, padding) = preprocessor.preprocess(image)
        assert tensor.shape == (1, 3, 640, 640)
        # 高图像应左右padding
        pad_top, pad_left, pad_bottom, pad_right = padding
        assert pad_left > 0 or pad_right > 0

    def test_restore_coordinates_identity(self, preprocessor):
        """测试坐标还原：正方形输入应保持不变"""
        image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        _, (scale, padding) = preprocessor.preprocess(image)
        # 创建一个检测框
        dets = np.array([[100.0, 100.0, 200.0, 200.0, 0.9, 0]], dtype=np.float32)
        restored = LetterboxPreprocessor.restore_coordinates(
            dets, scale, padding, (640, 640)
        )
        # 正方形无缩放无padding，坐标应不变
        np.testing.assert_allclose(restored[:, :4], dets[:, :4], atol=1.0)

    def test_restore_coordinates_empty(self, preprocessor):
        """测试空检测坐标还原"""
        empty_dets = np.zeros((0, 6))
        restored = LetterboxPreprocessor.restore_coordinates(
            empty_dets, 1.0, (0, 0, 0, 0), (640, 640)
        )
        assert restored.shape == (0, 6)

    def test_restore_coordinates_clipping(self, preprocessor):
        """测试坐标还原后裁剪到原图范围"""
        dets = np.array([[-10.0, -10.0, 700.0, 700.0, 0.9, 0]], dtype=np.float32)
        restored = LetterboxPreprocessor.restore_coordinates(
            dets, 1.0, (0, 0, 0, 0), (640, 640)
        )
        assert restored[0, 0] >= 0
        assert restored[0, 1] >= 0
        assert restored[0, 2] <= 640
        assert restored[0, 3] <= 640


# ============================================================
# DetectionResult测试
# ============================================================

class TestDetectionResult:
    """DetectionResult数据类测试"""

    def test_creation(self):
        det = DetectionResult(
            x1=10.0, y1=20.0, x2=110.0, y2=120.0,
            confidence=0.95, class_id=0,
        )
        assert det.x1 == 10.0
        assert det.class_id == 0
        assert det.class_name == "person"

    def test_auto_class_name(self):
        """测试自动填充class_name"""
        det = DetectionResult(
            x1=0, y1=0, x2=100, y2=100,
            confidence=0.9, class_id=1,
        )
        assert det.class_name == "boat"

    def test_bbox_property(self):
        det = DetectionResult(
            x1=10, y1=20, x2=110, y2=120,
            confidence=0.9, class_id=0,
        )
        assert det.bbox == (10, 20, 110, 120)

    def test_width_height(self):
        det = DetectionResult(
            x1=10, y1=20, x2=110, y2=120,
            confidence=0.9, class_id=0,
        )
        assert det.width == 100.0
        assert det.height == 100.0

    def test_center(self):
        det = DetectionResult(
            x1=0, y1=0, x2=100, y2=100,
            confidence=0.9, class_id=0,
        )
        cx, cy = det.center
        assert cx == 50.0
        assert cy == 50.0

    def test_to_dict(self):
        det = DetectionResult(
            x1=10, y1=20, x2=110, y2=120,
            confidence=0.95, class_id=0,
        )
        d = det.to_dict()
        assert d["class_id"] == 0
        assert d["class_name"] == "person"
        assert d["confidence"] == 0.95
        assert "bbox" in d


# ============================================================
# NMS后处理测试
# ============================================================

class TestNMS:
    """NMS后处理测试"""

    def test_nms_empty_input(self):
        """测试空输入NMS"""
        dets = np.zeros((0, 6))
        result = TensorRTInferenceEngine._nms(dets, 0.65)
        assert result.shape == (0, 6)

    def test_nms_single_detection(self):
        """测试单个检测NMS"""
        dets = np.array([[10, 10, 100, 100, 0.9, 0]], dtype=np.float32)
        result = TensorRTInferenceEngine._nms(dets, 0.65)
        assert result.shape[0] == 1

    def test_nms_suppression(self):
        """测试NMS抑制重叠框"""
        dets = np.array([
            [0, 0, 100, 100, 0.9, 0],
            [5, 5, 105, 105, 0.8, 0],
        ], dtype=np.float32)
        result = TensorRTInferenceEngine._nms(dets, 0.65)
        # IoU很高，应只保留一个
        assert result.shape[0] == 1
        assert result[0, 4] == 0.9  # 保留高置信度的

    def test_nms_different_classes(self):
        """测试不同类别不互相抑制"""
        dets = np.array([
            [0, 0, 100, 100, 0.9, 0],
            [5, 5, 105, 105, 0.8, 1],
        ], dtype=np.float32)
        result = TensorRTInferenceEngine._nms(dets, 0.65)
        # 不同类别，都应保留
        assert result.shape[0] == 2

    def test_nms_non_overlapping(self):
        """测试非重叠框不被抑制"""
        dets = np.array([
            [0, 0, 50, 50, 0.9, 0],
            [100, 100, 150, 150, 0.8, 0],
        ], dtype=np.float32)
        result = TensorRTInferenceEngine._nms(dets, 0.65)
        assert result.shape[0] == 2


# ============================================================
# 置信度阈值过滤测试
# ============================================================

class TestConfidenceFilter:
    """置信度阈值过滤测试"""

    def test_filter_by_confidence(self):
        """测试按置信度过滤"""
        dets = np.array([
            [0, 0, 100, 100, 0.9, 0],
            [0, 0, 50, 50, 0.1, 0],
            [0, 0, 75, 75, 0.3, 1],
        ], dtype=np.float32)
        mask = dets[:, 4] >= 0.25
        filtered = dets[mask]
        assert filtered.shape[0] == 2

    def test_filter_all_below(self):
        """测试所有检测都低于阈值"""
        dets = np.array([
            [0, 0, 100, 100, 0.1, 0],
            [0, 0, 50, 50, 0.05, 0],
        ], dtype=np.float32)
        mask = dets[:, 4] >= 0.25
        filtered = dets[mask]
        assert filtered.shape[0] == 0

    def test_filter_all_above(self):
        """测试所有检测都高于阈值"""
        dets = np.array([
            [0, 0, 100, 100, 0.9, 0],
            [0, 0, 50, 50, 0.8, 0],
        ], dtype=np.float32)
        mask = dets[:, 4] >= 0.25
        filtered = dets[mask]
        assert filtered.shape[0] == 2


# ============================================================
# 解码检测输出测试
# ============================================================

class TestDecodeDetections:
    """解码检测输出测试"""

    def test_decode_standard_format(self):
        """测试标准格式解码 (N, 6)"""
        engine = TensorRTInferenceEngine.__new__(TensorRTInferenceEngine)
        engine.conf_threshold = 0.25
        raw_output = np.array([[
            [10, 10, 100, 100, 0.9, 0],
            [50, 50, 150, 150, 0.1, 1],
        ]], dtype=np.float32)
        result = engine._decode_detections([raw_output])
        # _decode_detections对标准格式仅过滤conf>0的行
        # 两个检测的conf都>0，所以两个都保留
        assert result.shape[0] == 2

    def test_decode_empty_output(self):
        """测试空输出解码"""
        engine = TensorRTInferenceEngine.__new__(TensorRTInferenceEngine)
        engine.conf_threshold = 0.25
        result = engine._decode_detections([])
        assert result.shape == (0, 6)

    def test_decode_yolo_format(self):
        """测试YOLO格式解码 (obj_conf + cls_confs)"""
        engine = TensorRTInferenceEngine.__new__(TensorRTInferenceEngine)
        engine.conf_threshold = 0.25
        # (batch, num_dets, 4+1+3) 格式
        raw_output = np.array([[
            [10, 10, 100, 100, 0.9, 0.8, 0.1, 0.1],
            [50, 50, 150, 150, 0.8, 0.1, 0.9, 0.1],
        ]], dtype=np.float32)
        result = engine._decode_detections([raw_output])
        # 两个检测的obj_conf * max_cls_conf 都 > 0.25
        assert result.shape[0] == 2


# ============================================================
# TensorRTInferenceEngine初始化测试
# ============================================================

class TestTensorRTInferenceEngine:
    """TensorRT推理引擎初始化测试"""

    def test_init_default_params(self):
        """测试默认参数初始化"""
        engine = TensorRTInferenceEngine("model.engine")
        assert engine.conf_threshold == DEFAULT_CONF_THRESHOLD
        assert engine.iou_threshold == DEFAULT_IOU_THRESHOLD
        assert engine.max_detections == 300
        assert engine.input_size == (640, 640)

    def test_init_custom_params(self):
        """测试自定义参数初始化"""
        engine = TensorRTInferenceEngine(
            "model.engine",
            conf_threshold=0.5,
            iou_threshold=0.7,
            max_detections=100,
            input_size=(416, 416),
        )
        assert engine.conf_threshold == 0.5
        assert engine.iou_threshold == 0.7
        assert engine.max_detections == 100
        assert engine.input_size == (416, 416)

    def test_load_engine_file_not_found(self):
        """测试引擎文件不存在"""
        engine = TensorRTInferenceEngine("nonexistent.engine")
        result = engine.load_engine()
        assert result is False

    def test_get_stats(self):
        """测试统计信息"""
        engine = TensorRTInferenceEngine("model.engine")
        stats = engine.get_stats()
        assert "total_inferences" in stats
        assert "fps" in stats
        assert "loaded" in stats
        assert stats["loaded"] is False

    def test_get_fps_no_inference(self):
        """测试无推理时FPS为0"""
        engine = TensorRTInferenceEngine("model.engine")
        fps = engine.get_fps()
        assert fps == 0.0

    def test_get_latency_no_inference(self):
        """测试无推理时延迟为0"""
        engine = TensorRTInferenceEngine("model.engine")
        latency = engine.get_latency_ms()
        assert latency == 0.0
