"""
数据集模块单元测试

测试范围：
- SeaDronesSeeDataset加载与标注解析
- 数据增强策略正确性
- 类别映射正确性
- collate_fn功能
"""

import os
import tempfile
from pathlib import Path

import pytest
import numpy as np
import torch

from datasets.collate import collate_fn, collate_fn_with_masks, build_dataloader
from datasets.transforms import (
    TrainTransform,
    ValTransform,
    FogNoise,
    SunFlare,
    WaveOverlay,
    MosaicTransform,
    MixUpTransform,
    apply_albumentations_with_bboxes,
)
from datasets.sea_drones_see import SeaDronesSeeDataset
from models.detector.config import NUM_CLASSES, SDS_ID_MAP


# ============================================================
# collate_fn测试
# ============================================================

class TestCollateFn:
    """collate_fn 测试"""

    def test_basic_collate(self):
        """测试基本collate功能"""
        img1 = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        ann1 = np.array([[0, 0.5, 0.5, 0.2, 0.2]], dtype=np.float32)
        meta1 = {"img_path": "test1.jpg", "idx": 0}

        img2 = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        ann2 = np.array(
            [[1, 0.3, 0.3, 0.1, 0.1], [2, 0.7, 0.7, 0.15, 0.15]],
            dtype=np.float32,
        )
        meta2 = {"img_path": "test2.jpg", "idx": 1}

        batch = [(img1, ann1, meta1), (img2, ann2, meta2)]
        images, annotations, metas = collate_fn(batch)

        assert images.shape == (2, 3, 640, 640)
        assert annotations.shape == (2, 2, 5)  # max_N = 2
        assert len(metas) == 2

    def test_collate_with_empty_annotations(self):
        """测试空标注的collate"""
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        ann = np.zeros((0, 5), dtype=np.float32)
        meta = {"img_path": "test.jpg", "idx": 0}

        batch = [(img, ann, meta)]
        images, annotations, metas = collate_fn(batch)

        assert images.shape == (1, 3, 640, 640)
        assert annotations.shape == (1, 0, 5)

    def test_collate_with_masks(self):
        """测试带mask的collate"""
        img1 = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        ann1 = np.array([[0, 0.5, 0.5, 0.2, 0.2]], dtype=np.float32)
        meta1 = {"img_path": "test1.jpg", "idx": 0}

        img2 = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        ann2 = np.array(
            [[1, 0.3, 0.3, 0.1, 0.1], [2, 0.7, 0.7, 0.15, 0.15]],
            dtype=np.float32,
        )
        meta2 = {"img_path": "test2.jpg", "idx": 1}

        batch = [(img1, ann1, meta1), (img2, ann2, meta2)]
        images, annotations, masks, metas = collate_fn_with_masks(batch)

        assert images.shape == (2, 3, 640, 640)
        assert annotations.shape == (2, 2, 5)
        assert masks.shape == (2, 2)
        # 第一个样本有1个有效标注
        assert masks[0, 0] == 1.0
        assert masks[0, 1] == 0.0
        # 第二个样本有2个有效标注
        assert masks[1, 0] == 1.0
        assert masks[1, 1] == 1.0

    def test_collate_preserves_image_values(self):
        """测试collate后图像值范围"""
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        ann = np.zeros((0, 5), dtype=np.float32)
        meta = {"img_path": "test.jpg", "idx": 0}

        batch = [(img, ann, meta)]
        images, _, _ = collate_fn(batch)
        # 归一化后值应在[0, 1]范围
        assert images.min() >= 0.0
        assert images.max() <= 1.0

    def test_collate_tensor_input(self):
        """测试张量输入的collate"""
        img = torch.randn(3, 640, 640)
        ann = torch.zeros(0, 5)
        meta = {"img_path": "test.jpg", "idx": 0}

        batch = [(img, ann, meta)]
        images, annotations, metas = collate_fn(batch)
        assert images.shape == (1, 3, 640, 640)


# ============================================================
# 数据增强测试
# ============================================================

class TestTransforms:
    """数据增强测试"""

    def test_fog_noise(self):
        """测试雾气增强"""
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        transform = FogNoise(fog_intensity=0.3, p=1.0)
        result = transform(image=img)
        assert result["image"].shape == (640, 640, 3)
        assert result["image"].dtype == np.uint8

    def test_sun_flare(self):
        """测试太阳光晕增强"""
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        transform = SunFlare(flare_intensity=0.3, p=1.0)
        result = transform(image=img)
        assert result["image"].shape == (640, 640, 3)
        assert result["image"].dtype == np.uint8

    def test_wave_overlay(self):
        """测试水波纹增强"""
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        transform = WaveOverlay(wave_amplitude=5.0, p=1.0)
        result = transform(image=img)
        assert result["image"].shape == (640, 640, 3)
        assert result["image"].dtype == np.uint8

    def test_val_transform(self):
        """测试验证增强流水线"""
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        transform = ValTransform(img_size=640)
        bboxes = np.array([[0, 0.5, 0.5, 0.2, 0.2]], dtype=np.float32)
        result = transform(image=img, bboxes=bboxes)
        assert "image" in result
        assert "bboxes" in result

    def test_val_transform_output_size(self):
        """测试验证增强输出尺寸"""
        img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        transform = ValTransform(img_size=640)
        bboxes = np.zeros((0, 5), dtype=np.float32)
        result = transform(image=img, bboxes=bboxes)
        assert result["image"].shape == (640, 640, 3)

    def test_apply_albumentations_with_empty_bboxes(self):
        """测试空标注的albumentations变换"""
        from datasets.transforms import build_val_transform
        transform = build_val_transform(img_size=640)
        img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        bboxes = np.zeros((0, 5), dtype=np.float32)
        result = apply_albumentations_with_bboxes(transform, img, bboxes)
        assert "image" in result
        assert result["bboxes"].shape == (0, 5)

    def test_mosaic_transform_no_dataset(self):
        """测试无数据集时Mosaic不执行"""
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        bboxes = np.array([[0, 0.5, 0.5, 0.2, 0.2]], dtype=np.float32)
        mosaic = MosaicTransform(img_size=640, p=1.0)
        result = mosaic(image=img, bboxes=bboxes, dataset=None)
        assert "image" in result
        assert "bboxes" in result

    def test_mixup_transform_no_dataset(self):
        """测试无数据集时MixUp不执行"""
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        bboxes = np.array([[0, 0.5, 0.5, 0.2, 0.2]], dtype=np.float32)
        mixup = MixUpTransform(alpha=0.3, p=1.0)
        result = mixup(image=img, bboxes=bboxes, dataset=None)
        assert "image" in result
        assert "bboxes" in result


# ============================================================
# SeaDronesSeeDataset测试
# ============================================================

class TestSeaDronesSeeDataset:
    """SeaDronesSeeDataset数据集测试"""

    @pytest.fixture
    def temp_dataset_dir(self, tmp_path):
        """创建临时数据集目录"""
        # 创建目录结构
        img_dir = tmp_path / "images" / "train"
        lbl_dir = tmp_path / "labels" / "train"
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)

        # 创建虚拟图像文件（空文件，仅测试路径解析）
        for i in range(3):
            (img_dir / f"img_{i:04d}.jpg").write_bytes(b"")

        # 创建标注文件
        # img_0000: 1个person
        (lbl_dir / "img_0000.txt").write_text("0 0.5 0.5 0.2 0.3\n")
        # img_0001: 1个boat + 1个buoy
        (lbl_dir / "img_0001.txt").write_text("1 0.3 0.3 0.1 0.1\n2 0.7 0.7 0.15 0.15\n")
        # img_0002: 空标注
        (lbl_dir / "img_0002.txt").write_text("")

        return tmp_path

    def test_dataset_init(self, temp_dataset_dir):
        """测试数据集初始化"""
        dataset = SeaDronesSeeDataset(
            data_root=str(temp_dataset_dir),
            split="train",
            img_size=640,
        )
        assert len(dataset) == 3

    def test_class_mapping(self, temp_dataset_dir):
        """测试类别映射正确性"""
        dataset = SeaDronesSeeDataset(
            data_root=str(temp_dataset_dir),
            split="train",
            class_map=SDS_ID_MAP,
        )
        # SDS_ID_MAP: 0->0(person), 1->1(boat), 2->2(buoy)
        assert dataset.class_map == SDS_ID_MAP

    def test_annotation_parsing(self, temp_dataset_dir):
        """测试标注解析"""
        dataset = SeaDronesSeeDataset(
            data_root=str(temp_dataset_dir),
            split="train",
        )
        # img_0000有1个标注
        ann = dataset._load_annotations(0)
        assert ann.shape[1] == 5
        assert ann.shape[0] == 1
        # 类别ID应为映射后的值
        assert ann[0, 0] == 0  # person

    def test_annotation_parsing_multiple(self, temp_dataset_dir):
        """测试多标注解析"""
        dataset = SeaDronesSeeDataset(
            data_root=str(temp_dataset_dir),
            split="train",
        )
        # img_0001有2个标注
        ann = dataset._load_annotations(1)
        assert ann.shape[0] == 2
        assert ann[0, 0] == 1  # boat
        assert ann[1, 0] == 2  # buoy

    def test_annotation_parsing_empty(self, temp_dataset_dir):
        """测试空标注解析"""
        dataset = SeaDronesSeeDataset(
            data_root=str(temp_dataset_dir),
            split="train",
        )
        # img_0002无标注
        ann = dataset._load_annotations(2)
        assert ann.shape == (0, 5)

    def test_collate_fn_static(self):
        """测试SeaDronesSeeDataset静态collate_fn"""
        img1 = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        ann1 = np.array([[0, 0.5, 0.5, 0.2, 0.2]], dtype=np.float32)
        meta1 = {"img_path": "test1.jpg", "idx": 0}

        img2 = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        ann2 = np.zeros((0, 5), dtype=np.float32)
        meta2 = {"img_path": "test2.jpg", "idx": 1}

        batch = [(img1, ann1, meta1), (img2, ann2, meta2)]
        images, annotations, metas = SeaDronesSeeDataset.collate_fn(batch)

        assert images.shape[0] == 2
        assert images.shape[1] == 3
        assert len(metas) == 2

    def test_custom_class_map(self, temp_dataset_dir):
        """测试自定义类别映射"""
        # 将SDS类别0映射到本项目的类别2
        custom_map = {0: 2, 1: 1, 2: 0}
        dataset = SeaDronesSeeDataset(
            data_root=str(temp_dataset_dir),
            split="train",
            class_map=custom_map,
        )
        ann = dataset._load_annotations(0)
        # SDS类别0应映射到2
        assert ann[0, 0] == 2

    def test_invalid_annotation_skipped(self, temp_dataset_dir):
        """测试无效标注被跳过"""
        lbl_dir = temp_dataset_dir / "labels" / "train"
        # 写入一个无效标注（w<=0）
        (lbl_dir / "img_0000.txt").write_text("0 0.5 0.5 0.0 0.3\n0 0.5 0.5 0.2 0.3\n")

        dataset = SeaDronesSeeDataset(
            data_root=str(temp_dataset_dir),
            split="train",
        )
        ann = dataset._load_annotations(0)
        # 只有第二个标注有效
        assert ann.shape[0] == 1
        assert ann[0, 3] == 0.2  # w
