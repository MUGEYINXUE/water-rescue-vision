"""
SeaDronesSee 数据集加载器

支持YOLO格式标注解析（images/ + labels/ 目录结构），
实现SeaDronesSee原始类别到本项目类别的映射。
"""

import os
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from models.detector.config import SDS_CLASS_MAP, SDS_ID_MAP, NUM_CLASSES


class SeaDronesSeeDataset(Dataset):
    """
    SeaDronesSee 水上救援数据集

    目录结构要求：
        data_root/
        ├── images/
        │   ├── train/
        │   ├── val/
        │   └── test/
        └── labels/
            ├── train/
            ├── val/
            └── test/

    标注格式（YOLO格式，每行）：
        class_id cx cy w h
        其中 cx, cy, w, h 均为归一化值（0~1）

    类别映射（SDS原始 → 本项目）：
        human → person (0)
        boat  → boat   (1)
        buoy  → buoy   (2)
    """

    # 支持的图像扩展名
    IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        img_size: int = 640,
        transform: Optional[Callable] = None,
        class_map: Optional[Dict[int, int]] = None,
        cache: bool = False,
    ):
        """
        Args:
            data_root: 数据集根目录路径
            split: 数据集划分（train/val/test）
            img_size: 输入图像尺寸
            transform: 数据增强变换
            class_map: 类别ID映射（SDS原始ID → 本项目ID）
            cache: 是否缓存图像到内存
        """
        super().__init__()

        self.data_root = Path(data_root)
        self.split = split
        self.img_size = img_size
        self.transform = transform
        self.class_map = class_map if class_map is not None else SDS_ID_MAP
        self.cache = cache

        # 验证数据集路径
        self._validate_paths()

        # 加载图像和标注路径
        self.img_dir = self.data_root / "images" / self.split
        self.lbl_dir = self.data_root / "labels" / self.split

        self.img_paths = self._scan_images()
        self.lbl_paths = self._scan_labels()

        if len(self.img_paths) == 0:
            print(
                f"[WARNING] 在 {self.img_dir} 中未找到任何图像文件。"
                f"请确认数据集路径和划分是否正确。",
                file=sys.stderr,
            )

        # 图像缓存
        self._img_cache: Dict[int, np.ndarray] = {}

        print(
            f"[SeaDronesSeeDataset] split={split}, "
            f"images={len(self.img_paths)}, labels={len(self.lbl_paths)}"
        )

    def _validate_paths(self):
        """验证数据集路径是否有效"""
        if not self.data_root.exists():
            raise FileNotFoundError(
                f"数据集根目录不存在: {self.data_root}\n"
                f"请确认 data_root 路径是否正确。"
            )

        img_dir = self.data_root / "images" / self.split
        lbl_dir = self.data_root / "labels" / self.split

        if not img_dir.exists():
            raise FileNotFoundError(
                f"图像目录不存在: {img_dir}\n"
                f"请确认数据集目录结构和 split 参数是否正确。"
            )

        if not lbl_dir.exists():
            raise FileNotFoundError(
                f"标注目录不存在: {lbl_dir}\n"
                f"请确认数据集目录结构和 split 参数是否正确。"
            )

    def _scan_images(self) -> List[Path]:
        """扫描图像文件"""
        img_paths = []
        for ext in self.IMG_EXTENSIONS:
            img_paths.extend(sorted(self.img_dir.glob(f"*{ext}")))
            img_paths.extend(sorted(self.img_dir.glob(f"*{ext.upper()}")))
        # 去重（同文件名不同扩展名）
        seen = set()
        unique_paths = []
        for p in img_paths:
            stem = p.stem
            if stem not in seen:
                seen.add(stem)
                unique_paths.append(p)
        return unique_paths

    def _scan_labels(self) -> List[Path]:
        """扫描标注文件"""
        lbl_paths = sorted(self.lbl_dir.glob("*.txt"))
        return lbl_paths

    def _load_image(self, idx: int) -> np.ndarray:
        """加载图像"""
        if self.cache and idx in self._img_cache:
            return self._img_cache[idx]

        img_path = self.img_paths[idx]
        try:
            buf = np.fromfile(str(img_path), dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        except Exception:
            img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"无法读取图像: {img_path}")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.cache:
            self._img_cache[idx] = img

        return img

    def _load_annotations(self, idx: int) -> np.ndarray:
        """
        加载YOLO格式标注

        Returns:
            标注数组，形状为 [N, 5]，每行 (class_id, cx, cy, w, h)
            其中 cx, cy, w, h 为归一化值
        """
        img_path = self.img_paths[idx]
        lbl_path = self.lbl_dir / f"{img_path.stem}.txt"

        annotations = []

        if lbl_path.exists():
            with open(str(lbl_path), "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue

                    parts = line.split()
                    if len(parts) < 5:
                        continue

                    try:
                        sds_class_id = int(parts[0])
                        cx = float(parts[1])
                        cy = float(parts[2])
                        w = float(parts[3])
                        h = float(parts[4])
                    except (ValueError, IndexError):
                        continue

                    # 类别映射：SDS原始ID → 本项目ID
                    mapped_id = self.class_map.get(sds_class_id, -1)
                    if mapped_id < 0:
                        # 不在映射中的类别，跳过
                        continue

                    # 验证标注有效性
                    if w <= 0 or h <= 0:
                        continue
                    if cx < 0 or cx > 1 or cy < 0 or cy > 1:
                        continue

                    annotations.append([mapped_id, cx, cy, w, h])

        if len(annotations) > 0:
            return np.array(annotations, dtype=np.float32)
        else:
            return np.zeros((0, 5), dtype=np.float32)

    def __len__(self) -> int:
        """数据集大小"""
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray, dict]:
        """
        获取单个样本

        Returns:
            image: 图像数组 (H, W, 3)，uint8
            annotations: 标注数组 (N, 5)，(class_id, cx, cy, w, h)
            meta: 元信息字典
        """
        image = self._load_image(idx)
        annotations = self._load_annotations(idx)

        h, w = image.shape[:2]

        meta = {
            "img_path": str(self.img_paths[idx]),
            "img_shape": (h, w),
            "orig_shape": (h, w),
            "idx": idx,
        }

        # 应用数据增强
        if self.transform is not None:
            transformed = self.transform(image=image, bboxes=annotations)
            image = transformed["image"]
            annotations = transformed.get("bboxes", annotations)
            if isinstance(annotations, list):
                if len(annotations) > 0:
                    annotations = np.array(annotations, dtype=np.float32)
                else:
                    annotations = np.zeros((0, 5), dtype=np.float32)

        return image, annotations, meta

    def get_class_distribution(self) -> Dict[int, int]:
        """获取类别分布统计"""
        distribution = {i: 0 for i in range(NUM_CLASSES)}
        for idx in range(len(self)):
            annotations = self._load_annotations(idx)
            for ann in annotations:
                class_id = int(ann[0])
                if class_id in distribution:
                    distribution[class_id] += 1
        return distribution

    def get_img_info(self, idx: int) -> Dict:
        """获取图像信息（不加载完整图像）"""
        img_path = self.img_paths[idx]
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is not None:
            h, w = img.shape[:2]
        else:
            h, w = 0, 0
        return {
            "img_path": str(img_path),
            "height": h,
            "width": w,
        }

    @staticmethod
    def collate_fn(batch):
        """
        自定义 collate 函数，用于 DataLoader

        将不同大小的标注对齐到相同长度（动态padding）

        Args:
            batch: [(image, annotations, meta), ...]

        Returns:
            images: 图像张量 (B, 3, H, W)
            annotations: 标注张量 (B, max_N, 5)，不足部分用0填充
            meta_list: 元信息列表
        """
        images = []
        annotations = []
        meta_list = []

        max_num_ann = 0
        for img, ann, meta in batch:
            images.append(img)
            annotations.append(ann)
            meta_list.append(meta)
            max_num_ann = max(max_num_ann, ann.shape[0])

        # 动态padding标注
        padded_annotations = []
        for ann in annotations:
            if ann.shape[0] < max_num_ann:
                pad = np.zeros(
                    (max_num_ann - ann.shape[0], 5), dtype=np.float32
                )
                padded = np.concatenate([ann, pad], axis=0)
            else:
                padded = ann
            padded_annotations.append(padded)

        # 转换为张量
        images_tensor = []
        for img in images:
            if isinstance(img, np.ndarray):
                # HWC -> CHW, 归一化到 [0, 1]
                img_t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            else:
                img_t = img
            images_tensor.append(img_t)

        images_tensor = torch.stack(images_tensor, dim=0)
        annotations_tensor = torch.from_numpy(
            np.stack(padded_annotations, axis=0)
        )

        return images_tensor, annotations_tensor, meta_list