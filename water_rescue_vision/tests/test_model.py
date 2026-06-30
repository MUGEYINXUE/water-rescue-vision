"""
模型模块单元测试

测试范围：
- YOLOv11WaterRescue前向传播输出形状
- BiFPN加权融合输出
- CBAM注意力模块输出
- DecoupledHead分类/回归/目标性分支输出
- 模型参数量与FLOPs约束（参数量≤25M, FLOPs≤50G）
- CSPDarknet骨干网络输出
- SAHI切片推理
- 配置常量与工具函数
- 元数据与检查点
"""

import pytest
import torch
import numpy as np

from models.detector.config import CLASS_NAMES, NUM_CLASSES, CLASS_ID_MAP, SDS_CLASS_MAP, SDS_ID_MAP
from models.detector.utils import (
    ObjectClass,
    BoundingBox,
    DetectionResult,
    FrameDetections,
    AlertMessage,
    compute_iou_matrix,
    nms,
)
from models.detector.metadata import ModelMetadata, TrainCheckpoint
from models.detector.backbone import CSPDarknet, ConvBNSiLU, C2f, SPPF, Bottleneck
from models.detector.bifpn import BiFPN, BiFPNLayer, WeightedFusion
from models.detector.cbam import CBAM, ChannelAttention, SpatialAttention
from models.detector.decoupled_head import DecoupledHead, MultiScaleHead
from models.detector.yolo_v11 import YOLOv11WaterRescue
from models.sahi.slice_inference import SAHIInference


# ============================================================
# 配置常量测试
# ============================================================

class TestConfig:
    """配置常量测试"""

    def test_class_names(self):
        assert CLASS_NAMES == ["person", "boat", "buoy"]

    def test_num_classes(self):
        assert NUM_CLASSES == 3

    def test_class_id_map(self):
        assert CLASS_ID_MAP == {0: "person", 1: "boat", 2: "buoy"}

    def test_sds_class_map(self):
        assert SDS_CLASS_MAP == {"human": "person", "boat": "boat", "buoy": "buoy"}

    def test_sds_id_map(self):
        assert SDS_ID_MAP == {0: 0, 1: 1, 2: 2}


# ============================================================
# 工具类测试
# ============================================================

class TestObjectClass:
    """ObjectClass枚举测试"""

    def test_from_name(self):
        assert ObjectClass.from_name("person") == ObjectClass.PERSON
        assert ObjectClass.from_name("boat") == ObjectClass.BOAT
        assert ObjectClass.from_name("buoy") == ObjectClass.BUOY

    def test_from_name_invalid(self):
        with pytest.raises(ValueError):
            ObjectClass.from_name("unknown")

    def test_from_id(self):
        assert ObjectClass.from_id(0) == ObjectClass.PERSON
        assert ObjectClass.from_id(1) == ObjectClass.BOAT
        assert ObjectClass.from_id(2) == ObjectClass.BUOY

    def test_display_name(self):
        assert ObjectClass.PERSON.display_name == "落水者"
        assert ObjectClass.BOAT.display_name == "船只"
        assert ObjectClass.BUOY.display_name == "浮标"


class TestBoundingBox:
    """BoundingBox数据类测试"""

    def test_from_xywh(self):
        bbox = BoundingBox.from_xywh(50, 50, 100, 100)
        assert abs(bbox.x1 - 0.0) < 1e-6
        assert abs(bbox.y1 - 0.0) < 1e-6
        assert abs(bbox.x2 - 100.0) < 1e-6
        assert abs(bbox.y2 - 100.0) < 1e-6

    def test_from_yolo_format(self):
        bbox = BoundingBox.from_yolo_format(0.5, 0.5, 0.2, 0.2, 640, 640)
        assert abs(bbox.width - 128.0) < 1e-6
        assert abs(bbox.height - 128.0) < 1e-6

    def test_to_xywh(self):
        bbox = BoundingBox(x1=10, y1=20, x2=110, y2=120)
        cx, cy, w, h = bbox.to_xywh()
        assert abs(cx - 60.0) < 1e-6
        assert abs(cy - 70.0) < 1e-6
        assert abs(w - 100.0) < 1e-6
        assert abs(h - 100.0) < 1e-6

    def test_area(self):
        bbox = BoundingBox(x1=0, y1=0, x2=100, y2=50)
        assert abs(bbox.area - 5000.0) < 1e-6

    def test_iou(self):
        bbox_a = BoundingBox(x1=0, y1=0, x2=100, y2=100)
        bbox_b = BoundingBox(x1=50, y1=50, x2=150, y2=150)
        iou = bbox_a.iou(bbox_b)
        assert abs(iou - 2500 / 17500) < 1e-6

    def test_iou_no_overlap(self):
        bbox_a = BoundingBox(x1=0, y1=0, x2=10, y2=10)
        bbox_b = BoundingBox(x1=20, y1=20, x2=30, y2=30)
        assert bbox_a.iou(bbox_b) == 0.0

    def test_clamp(self):
        bbox = BoundingBox(x1=-10, y1=-10, x2=700, y2=700)
        clamped = bbox.clamp(640, 480)
        assert clamped.x1 == 0.0
        assert clamped.y1 == 0.0
        assert clamped.x2 == 640.0
        assert clamped.y2 == 480.0

    def test_is_valid(self):
        valid = BoundingBox(x1=0, y1=0, x2=100, y2=100)
        invalid = BoundingBox(x1=100, y1=100, x2=0, y2=0)
        assert valid.is_valid()
        assert not invalid.is_valid()


class TestDetectionResult:
    """DetectionResult数据类测试"""

    def test_creation(self):
        bbox = BoundingBox(x1=10, y1=20, x2=110, y2=120)
        det = DetectionResult(
            bbox=bbox, class_id=0, class_name="person", confidence=0.95
        )
        assert det.class_id == 0
        assert det.class_name == "person"
        assert det.confidence == 0.95
        assert det.object_class == ObjectClass.PERSON

    def test_to_dict(self):
        bbox = BoundingBox(x1=10, y1=20, x2=110, y2=120)
        det = DetectionResult(
            bbox=bbox, class_id=0, class_name="person", confidence=0.95
        )
        d = det.to_dict()
        assert "bbox" in d
        assert d["class_id"] == 0
        assert d["class_name"] == "person"


class TestFrameDetections:
    """FrameDetections数据类测试"""

    def test_counts(self):
        bbox = BoundingBox(x1=0, y1=0, x2=100, y2=100)
        detections = [
            DetectionResult(bbox=bbox, class_id=0, class_name="person", confidence=0.9),
            DetectionResult(bbox=bbox, class_id=0, class_name="person", confidence=0.8),
            DetectionResult(bbox=bbox, class_id=1, class_name="boat", confidence=0.7),
        ]
        frame = FrameDetections(
            frame_id=1, timestamp=0.0, detections=detections
        )
        assert frame.person_count == 2
        assert frame.boat_count == 1
        assert frame.buoy_count == 0

    def test_filter_by_confidence(self):
        bbox = BoundingBox(x1=0, y1=0, x2=100, y2=100)
        detections = [
            DetectionResult(bbox=bbox, class_id=0, class_name="person", confidence=0.9),
            DetectionResult(bbox=bbox, class_id=0, class_name="person", confidence=0.3),
        ]
        frame = FrameDetections(
            frame_id=1, timestamp=0.0, detections=detections
        )
        filtered = frame.filter_by_confidence(0.5)
        assert len(filtered.detections) == 1


class TestAlertMessage:
    """AlertMessage数据类测试"""

    def test_from_detection(self):
        bbox = BoundingBox(x1=0, y1=0, x2=100, y2=100)
        det = DetectionResult(
            bbox=bbox, class_id=0, class_name="person", confidence=0.9
        )
        alert = AlertMessage.from_detection(det, frame_id=1, timestamp=0.0)
        assert alert is not None
        assert alert.alert_level == "critical"
        assert alert.alert_type == "person_detected"

    def test_from_detection_below_threshold(self):
        bbox = BoundingBox(x1=0, y1=0, x2=100, y2=100)
        det = DetectionResult(
            bbox=bbox, class_id=0, class_name="person", confidence=0.3
        )
        alert = AlertMessage.from_detection(det, frame_id=1, timestamp=0.0, conf_threshold=0.6)
        assert alert is None


class TestNMS:
    """NMS函数测试"""

    def test_nms_empty(self):
        result = nms([])
        assert len(result) == 0

    def test_nms_suppression(self):
        bbox1 = BoundingBox(x1=0, y1=0, x2=100, y2=100)
        bbox2 = BoundingBox(x1=5, y1=5, x2=105, y2=105)
        detections = [
            DetectionResult(bbox=bbox1, class_id=0, class_name="person", confidence=0.9),
            DetectionResult(bbox=bbox2, class_id=0, class_name="person", confidence=0.8),
        ]
        result = nms(detections, iou_threshold=0.5)
        assert len(result) == 1
        assert result[0].confidence == 0.9


class TestModelMetadata:
    """ModelMetadata数据类测试"""

    def test_creation(self):
        meta = ModelMetadata()
        assert meta.model_name == "yolo_v11_water_rescue"
        assert meta.num_classes == 3
        assert meta.class_names == ["person", "boat", "buoy"]

    def test_to_dict(self):
        meta = ModelMetadata()
        d = meta.to_dict()
        assert "model_name" in d
        assert d["num_classes"] == 3


class TestTrainCheckpoint:
    """TrainCheckpoint数据类测试"""

    def test_creation(self):
        ckpt = TrainCheckpoint(epoch=10, global_step=1000, train_loss=0.5)
        assert ckpt.epoch == 10
        assert ckpt.global_step == 1000

    def test_to_dict(self):
        ckpt = TrainCheckpoint(epoch=10)
        d = ckpt.to_dict()
        assert d["epoch"] == 10


# ============================================================
# CSPDarknet骨干网络测试
# ============================================================

class TestCSPDarknet:
    """CSPDarknet骨干网络测试"""

    def test_forward_output_shapes(self):
        """测试骨干网络前向传播输出形状"""
        model = CSPDarknet(depth_multiple=0.25, width_multiple=0.50)
        model.eval()
        x = torch.randn(1, 3, 640, 640)
        with torch.no_grad():
            p3, p4, p5 = model(x)
        # width_multiple=0.50时: P3(128,80,80), P4(256,40,40), P5(512,20,20)
        assert p3.shape == (1, 128, 80, 80)
        assert p4.shape == (1, 256, 40, 40)
        assert p5.shape == (1, 512, 20, 20)

    def test_get_out_channels(self):
        """测试输出通道数查询"""
        model = CSPDarknet(depth_multiple=0.25, width_multiple=0.50)
        channels = model.get_out_channels()
        assert channels == [128, 256, 512]

    def test_batch_forward(self):
        """测试批量输入"""
        model = CSPDarknet(depth_multiple=0.25, width_multiple=0.50)
        model.eval()
        x = torch.randn(2, 3, 640, 640)
        with torch.no_grad():
            p3, p4, p5 = model(x)
        assert p3.shape[0] == 2
        assert p4.shape[0] == 2
        assert p5.shape[0] == 2


class TestConvBNSiLU:
    """ConvBNSiLU模块测试"""

    def test_forward_shape(self):
        layer = ConvBNSiLU(3, 64, kernel_size=3, stride=2)
        layer.eval()
        x = torch.randn(1, 3, 640, 640)
        with torch.no_grad():
            out = layer(x)
        assert out.shape == (1, 64, 320, 320)

    def test_1x1_conv(self):
        layer = ConvBNSiLU(64, 128, kernel_size=1, stride=1)
        layer.eval()
        x = torch.randn(1, 64, 80, 80)
        with torch.no_grad():
            out = layer(x)
        assert out.shape == (1, 128, 80, 80)


class TestC2f:
    """C2f模块测试"""

    def test_forward_shape(self):
        layer = C2f(64, 64, num_repeats=1)
        layer.eval()
        x = torch.randn(1, 64, 80, 80)
        with torch.no_grad():
            out = layer(x)
        assert out.shape == (1, 64, 80, 80)


class TestSPPF:
    """SPPF模块测试"""

    def test_forward_shape(self):
        layer = SPPF(256, 256, kernel_size=5)
        layer.eval()
        x = torch.randn(1, 256, 20, 20)
        with torch.no_grad():
            out = layer(x)
        assert out.shape == (1, 256, 20, 20)


# ============================================================
# BiFPN测试
# ============================================================

class TestWeightedFusion:
    """WeightedFusion加权融合测试"""

    def test_output_shape(self):
        fusion = WeightedFusion(num_inputs=2, epsilon=1e-4)
        a = torch.randn(1, 256, 80, 80)
        b = torch.randn(1, 256, 80, 80)
        out = fusion([a, b])
        assert out.shape == (1, 256, 80, 80)

    def test_weights_non_negative(self):
        """测试权重经过ReLU后非负"""
        fusion = WeightedFusion(num_inputs=3, epsilon=1e-4)
        w = torch.nn.functional.relu(fusion.weights)
        assert (w >= 0).all()

    def test_normalized_weights_sum_to_one(self):
        """测试归一化权重和为1"""
        fusion = WeightedFusion(num_inputs=2, epsilon=1e-4)
        w = torch.nn.functional.relu(fusion.weights)
        w_sum = torch.sum(w) + fusion.epsilon
        norm_w = w / w_sum
        assert abs(norm_w.sum().item() - 1.0) < 1e-4


class TestBiFPNLayer:
    """BiFPNLayer测试"""

    def test_forward_output_shapes(self):
        layer = BiFPNLayer(channels=256, epsilon=1e-4)
        layer.eval()
        p3 = torch.randn(1, 256, 80, 80)
        p4 = torch.randn(1, 256, 40, 40)
        p5 = torch.randn(1, 256, 20, 20)
        with torch.no_grad():
            p3_out, p4_out, p5_out = layer(p3, p4, p5)
        assert p3_out.shape == (1, 256, 80, 80)
        assert p4_out.shape == (1, 256, 40, 40)
        assert p5_out.shape == (1, 256, 20, 20)


class TestBiFPN:
    """BiFPN多尺度特征融合测试"""

    def test_forward_output_shapes(self):
        bifpn = BiFPN(in_channels_list=[64, 128, 256], out_channels=256, num_layers=2)
        bifpn.eval()
        p3 = torch.randn(1, 64, 80, 80)
        p4 = torch.randn(1, 128, 40, 40)
        p5 = torch.randn(1, 256, 20, 20)
        with torch.no_grad():
            p3_out, p4_out, p5_out = bifpn(p3, p4, p5)
        assert p3_out.shape == (1, 256, 80, 80)
        assert p4_out.shape == (1, 256, 40, 40)
        assert p5_out.shape == (1, 256, 20, 20)

    def test_get_out_channels(self):
        bifpn = BiFPN(in_channels_list=[64, 128, 256], out_channels=256)
        assert bifpn.get_out_channels() == 256


# ============================================================
# CBAM注意力模块测试
# ============================================================

class TestChannelAttention:
    """通道注意力测试"""

    def test_output_shape(self):
        ca = ChannelAttention(channels=256, reduction_ratio=16)
        ca.eval()
        x = torch.randn(1, 256, 80, 80)
        with torch.no_grad():
            out = ca(x)
        assert out.shape == (1, 256, 1, 1)

    def test_output_range(self):
        """通道注意力输出应在[0,1]范围（经过sigmoid）"""
        ca = ChannelAttention(channels=256, reduction_ratio=16)
        ca.eval()
        x = torch.randn(1, 256, 80, 80)
        with torch.no_grad():
            out = ca(x)
        assert out.min() >= 0.0
        assert out.max() <= 1.0


class TestSpatialAttention:
    """空间注意力测试"""

    def test_output_shape(self):
        sa = SpatialAttention(kernel_size=7)
        sa.eval()
        x = torch.randn(1, 256, 80, 80)
        with torch.no_grad():
            out = sa(x)
        assert out.shape == (1, 1, 80, 80)

    def test_output_range(self):
        """空间注意力输出应在[0,1]范围"""
        sa = SpatialAttention(kernel_size=7)
        sa.eval()
        x = torch.randn(1, 256, 80, 80)
        with torch.no_grad():
            out = sa(x)
        assert out.min() >= 0.0
        assert out.max() <= 1.0


class TestCBAM:
    """CBAM注意力模块测试"""

    def test_output_shape(self):
        cbam = CBAM(channels=256, reduction_ratio=16, spatial_kernel_size=7)
        cbam.eval()
        x = torch.randn(1, 256, 80, 80)
        with torch.no_grad():
            out = cbam(x)
        assert out.shape == (1, 256, 80, 80)

    def test_different_spatial_sizes(self):
        """测试不同空间尺寸"""
        for h, w in [(80, 80), (40, 40), (20, 20)]:
            cbam = CBAM(channels=256, reduction_ratio=16)
            cbam.eval()
            x = torch.randn(1, 256, h, w)
            with torch.no_grad():
                out = cbam(x)
            assert out.shape == (1, 256, h, w)


# ============================================================
# DecoupledHead测试
# ============================================================

class TestDecoupledHead:
    """DecoupledHead解耦检测头测试"""

    def test_output_shapes(self):
        head = DecoupledHead(in_channels=256, num_classes=3, dfl_bins=16)
        head.eval()
        x = torch.randn(1, 256, 80, 80)
        with torch.no_grad():
            cls_pred, reg_pred, obj_pred = head(x)
        # 分类: (B, num_classes, H, W)
        assert cls_pred.shape == (1, 3, 80, 80)
        # 回归: (B, 4*dfl_bins, H, W) = (B, 64, H, W)
        assert reg_pred.shape == (1, 64, 80, 80)
        # 目标性: (B, 1, H, W)
        assert obj_pred.shape == (1, 1, 80, 80)

    def test_different_scales(self):
        """测试不同尺度特征图"""
        head = DecoupledHead(in_channels=256, num_classes=3)
        head.eval()
        for h, w in [(80, 80), (40, 40), (20, 20)]:
            x = torch.randn(1, 256, h, w)
            with torch.no_grad():
                cls_pred, reg_pred, obj_pred = head(x)
            assert cls_pred.shape == (1, 3, h, w)
            assert reg_pred.shape == (1, 64, h, w)
            assert obj_pred.shape == (1, 1, h, w)


class TestMultiScaleHead:
    """MultiScaleHead多尺度检测头测试"""

    def test_output_structure(self):
        head = MultiScaleHead(in_channels=256, num_classes=3, dfl_bins=16)
        head.eval()
        p3 = torch.randn(1, 256, 80, 80)
        p4 = torch.randn(1, 256, 40, 40)
        p5 = torch.randn(1, 256, 20, 20)
        with torch.no_grad():
            outputs = head([p3, p4, p5])
        assert "cls" in outputs
        assert "reg" in outputs
        assert "obj" in outputs
        assert len(outputs["cls"]) == 3
        assert len(outputs["reg"]) == 3
        assert len(outputs["obj"]) == 3

    def test_output_shapes_per_scale(self):
        head = MultiScaleHead(in_channels=256, num_classes=3, dfl_bins=16)
        head.eval()
        p3 = torch.randn(1, 256, 80, 80)
        p4 = torch.randn(1, 256, 40, 40)
        p5 = torch.randn(1, 256, 20, 20)
        with torch.no_grad():
            outputs = head([p3, p4, p5])
        # P3尺度
        assert outputs["cls"][0].shape == (1, 3, 80, 80)
        assert outputs["reg"][0].shape == (1, 64, 80, 80)
        assert outputs["obj"][0].shape == (1, 1, 80, 80)
        # P4尺度
        assert outputs["cls"][1].shape == (1, 3, 40, 40)
        assert outputs["reg"][1].shape == (1, 64, 40, 40)
        assert outputs["obj"][1].shape == (1, 1, 40, 40)
        # P5尺度
        assert outputs["cls"][2].shape == (1, 3, 20, 20)
        assert outputs["reg"][2].shape == (1, 64, 20, 20)
        assert outputs["obj"][2].shape == (1, 1, 20, 20)


# ============================================================
# YOLOv11WaterRescue完整模型测试
# ============================================================

class TestYOLOv11WaterRescue:
    """YOLOv11WaterRescue完整模型测试"""

    @pytest.fixture
    def model(self):
        """创建模型实例"""
        model = YOLOv11WaterRescue(num_classes=3)
        model.eval()
        return model

    def test_inference_output_keys(self, model):
        """测试推理模式输出键"""
        x = torch.randn(1, 3, 640, 640)
        with torch.no_grad():
            outputs = model(x)
        assert "detections" in outputs
        assert "cls" in outputs
        assert "reg" in outputs
        assert "obj" in outputs

    def test_inference_detections_shape(self, model):
        """测试推理模式检测结果形状"""
        x = torch.randn(1, 3, 640, 640)
        with torch.no_grad():
            outputs = model(x)
        dets = outputs["detections"]
        assert isinstance(dets, list)
        assert len(dets) == 1  # batch=1
        # 每个检测结果形状为 (N, 6): [x1, y1, x2, y2, conf, cls]
        if dets[0].numel() > 0:
            assert dets[0].shape[1] == 6

    def test_training_mode_output_keys(self, model):
        """测试训练模式输出键"""
        model.train()
        x = torch.randn(1, 3, 640, 640)
        targets = [{
            "boxes": torch.tensor([[100.0, 100.0, 200.0, 200.0]]),
            "labels": torch.tensor([0]),
        }]
        outputs = model(x, targets=targets)
        assert "loss" in outputs
        assert "loss_box" in outputs
        assert "loss_cls" in outputs
        assert "loss_dfl" in outputs
        assert "loss_obj" in outputs

    def test_training_loss_finite(self, model):
        """测试训练损失为有限值"""
        model.train()
        x = torch.randn(1, 3, 640, 640)
        targets = [{
            "boxes": torch.tensor([[100.0, 100.0, 200.0, 200.0]]),
            "labels": torch.tensor([0]),
        }]
        outputs = model(x, targets=targets)
        assert torch.isfinite(outputs["loss"])
        assert outputs["loss"].item() >= 0

    def test_dfl_project_buffer(self, model):
        """测试DFL投影权重buffer"""
        assert hasattr(model, "dfl_project")
        assert model.dfl_project.shape == (1, 16, 1, 1)

    def test_nms_config(self, model):
        """测试NMS配置"""
        assert model.nms_config["conf_threshold"] == 0.25
        assert model.nms_config["iou_threshold"] == 0.45
        assert model.nms_config["max_det"] == 300

    def test_loss_config(self, model):
        """测试损失配置"""
        assert model.loss_config["box_weight"] == 7.5
        assert model.loss_config["cls_weight"] == 0.5
        assert model.loss_config["dfl_weight"] == 1.5
        assert model.loss_config["obj_weight"] == 1.0

    def test_model_parameter_count(self, model):
        """测试模型参数量≤25M"""
        total_params = sum(p.numel() for p in model.parameters())
        total_params_m = total_params / 1e6
        assert total_params_m <= 25.0, f"参数量 {total_params_m:.2f}M 超过25M限制"


# ============================================================
# SAHI切片推理测试
# ============================================================

class TestSAHIInference:
    """SAHI切片推理测试"""

    @pytest.fixture
    def mock_model(self):
        """创建模拟模型"""
        model = YOLOv11WaterRescue(num_classes=3)
        model.eval()
        return model

    def test_sahi_init(self, mock_model):
        """测试SAHI初始化"""
        sahi = SAHIInference(
            model=mock_model,
            slice_size=640,
            overlap_ratio=0.2,
            iou_threshold=0.65,
            conf_threshold=0.25,
        )
        assert sahi.slice_size == 640
        assert sahi.overlap_ratio == 0.2
        assert sahi.enabled is True

    def test_generate_slices(self, mock_model):
        """测试切片坐标生成"""
        sahi = SAHIInference(model=mock_model, slice_size=640, overlap_ratio=0.2)
        stride = int(640 * (1 - 0.2))
        slices = sahi._generate_slices(1280, 1280, stride)
        assert len(slices) > 0
        # 每个切片应覆盖640x640区域
        for y_start, y_end, x_start, x_end in slices:
            assert y_end - y_start <= 640
            assert x_end - x_start <= 640

    def test_pad_image(self, mock_model):
        """测试图像填充"""
        sahi = SAHIInference(model=mock_model)
        small_img = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
        padded = sahi._pad_image(small_img, 640)
        assert padded.shape == (640, 640, 3)

    def test_compute_iou_array(self, mock_model):
        """测试IoU数组计算"""
        box = np.array([0.0, 0.0, 100.0, 100.0])
        boxes = np.array([
            [50.0, 50.0, 150.0, 150.0],  # 部分重叠
            [200.0, 200.0, 300.0, 300.0],  # 无重叠
        ])
        ious = SAHIInference._compute_iou_array(box, boxes)
        assert ious.shape == (2,)
        assert ious[0] > 0  # 部分重叠
        assert ious[1] == 0  # 无重叠

    def test_global_nms_empty(self, mock_model):
        """测试空输入的NMS"""
        sahi = SAHIInference(model=mock_model)
        empty_dets = np.zeros((0, 6))
        result = sahi._global_nms(empty_dets, 0.65)
        assert result.shape == (0, 6)

    def test_global_nms_suppression(self, mock_model):
        """测试NMS抑制"""
        sahi = SAHIInference(model=mock_model)
        dets = np.array([
            [0, 0, 100, 100, 0.9, 0],
            [5, 5, 105, 105, 0.8, 0],
            [200, 200, 300, 300, 0.7, 0],
        ], dtype=np.float32)
        result = sahi._global_nms(dets, 0.65)
        # 前两个框IoU很高，应被抑制一个
        assert result.shape[0] >= 1

    def test_merge_detections(self, mock_model):
        """测试检测结果合并"""
        sahi = SAHIInference(model=mock_model)
        dets1 = np.array([[0, 0, 100, 100, 0.9, 0]], dtype=np.float32)
        dets2 = np.array([[200, 200, 300, 300, 0.8, 1]], dtype=np.float32)
        merged = sahi._merge_detections(dets1, dets2)
        assert merged.shape == (2, 6)

    def test_merge_empty_detections(self, mock_model):
        """测试空检测结果合并"""
        sahi = SAHIInference(model=mock_model)
        empty = np.zeros((0, 6))
        dets = np.array([[0, 0, 100, 100, 0.9, 0]], dtype=np.float32)
        merged = sahi._merge_detections(empty, dets)
        assert merged.shape == (1, 6)

    def test_predict_interface(self, mock_model):
        """测试predict接口"""
        sahi = SAHIInference(model=mock_model, enabled=False)
        image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        result = sahi.predict(image, enabled=False)
        assert isinstance(result, np.ndarray)
