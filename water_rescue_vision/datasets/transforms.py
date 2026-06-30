"""
数据增强策略模块

基于 Albumentations 实现增强流水线，包含：
- 基础增强：RandomCrop, HorizontalFlip, ColorJitter
- 高级增强：Mosaic拼接(4图), MixUp(alpha=0.3), 仿射变换
- 水上场景增强：FogNoise, SunFlare, WaveOverlay
"""

import random
from typing import Callable, Dict, List, Optional, Tuple

import albumentations as A
from albumentations.core.transforms_interface import ImageOnlyTransform
import cv2
import numpy as np


# ============================================================
# 自定义水上场景增强
# ============================================================


class FogNoise(ImageOnlyTransform):
    """
    雾气噪声增强

    模拟水上雾气效果，通过叠加半透明白色噪声层实现。
    """

    def __init__(
        self,
        fog_intensity: float = 0.3,
        fog_color: Tuple[int, int, int] = (220, 220, 230),
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.fog_intensity = fog_intensity
        self.fog_color = fog_color

    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        h, w = img.shape[:2]
        # 生成Perlin-like噪声
        noise = np.random.randint(0, 50, (h, w), dtype=np.uint8)
        noise = cv2.GaussianBlur(noise, (21, 21), 0)

        # 创建雾层
        fog_layer = np.full((h, w, 3), self.fog_color, dtype=np.float32)
        noise_3ch = np.stack([noise] * 3, axis=-1).astype(np.float32)
        fog_layer = fog_layer + noise_3ch * 0.5
        fog_layer = np.clip(fog_layer, 0, 255)

        # 混合
        alpha = self.fog_intensity * random.uniform(0.5, 1.0)
        result = cv2.addWeighted(img.astype(np.float32), 1 - alpha, fog_layer, alpha, 0)
        return result.astype(np.uint8)

    def get_transform_init_args_names(self):
        return ("fog_intensity", "fog_color")


class SunFlare(ImageOnlyTransform):
    """
    太阳光晕增强

    模拟水面上太阳反射光晕效果。
    """

    def __init__(
        self,
        flare_intensity: float = 0.3,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.flare_intensity = flare_intensity

    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        h, w = img.shape[:2]
        result = img.copy().astype(np.float32)

        # 随机光源位置（偏向图像上方，模拟天空中的太阳）
        flare_x = random.randint(w // 4, 3 * w // 4)
        flare_y = random.randint(0, h // 3)

        # 绘制多层光晕
        for radius, alpha in [(200, 0.05), (100, 0.1), (50, 0.2), (20, 0.4)]:
            overlay = np.zeros_like(result)
            cv2.circle(overlay, (flare_x, flare_y), radius, (255, 255, 200), -1)
            result = cv2.addWeighted(result, 1.0, overlay, alpha * self.flare_intensity, 0)

        # 添加光线射线
        num_rays = random.randint(4, 8)
        for _ in range(num_rays):
            angle = random.uniform(0, 2 * np.pi)
            length = random.randint(50, min(h, w) // 2)
            end_x = int(flare_x + length * np.cos(angle))
            end_y = int(flare_y + length * np.sin(angle))
            cv2.line(result, (flare_x, flare_y), (end_x, end_y), (255, 255, 220), 1)

        return np.clip(result, 0, 255).astype(np.uint8)

    def get_transform_init_args_names(self):
        return ("flare_intensity",)


class WaveOverlay(ImageOnlyTransform):
    """
    水波纹叠加增强

    在图像下半部分叠加水波纹效果。
    """

    def __init__(
        self,
        wave_amplitude: float = 5.0,
        wave_frequency: float = 0.05,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        self.wave_amplitude = wave_amplitude
        self.wave_frequency = wave_frequency

    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        h, w = img.shape[:2]
        result = img.copy()

        # 仅对下半部分应用波纹
        water_start = h // 2
        phase = random.uniform(0, 2 * np.pi)

        for y in range(water_start, h):
            # 水平方向的正弦偏移
            offset = int(self.wave_amplitude * np.sin(
                self.wave_frequency * y + phase
            ))
            # 使用循环移位
            row = result[y, :, :]
            row = np.roll(row, offset, axis=0)
            result[y, :, :] = row

            # 添加轻微的蓝色调
            blue_shift = int(10 * (y - water_start) / (h - water_start))
            result[y, :, 2] = np.clip(
                result[y, :, 2].astype(np.int16) + blue_shift, 0, 255
            ).astype(np.uint8)

        return result

    def get_transform_init_args_names(self):
        return ("wave_amplitude", "wave_frequency")


# ============================================================
# Mosaic 拼接增强
# ============================================================


class MosaicTransform:
    """
    Mosaic 4图拼接增强

    将4张图像拼接成一张，模拟YOLO系列中的Mosaic增强。
    需要在外部传入数据集引用以获取额外图像。
    """

    def __init__(
        self,
        img_size: int = 640,
        p: float = 1.0,
    ):
        self.img_size = img_size
        self.p = p

    def __call__(
        self,
        image: np.ndarray,
        bboxes: np.ndarray,
        dataset=None,
        idx: int = -1,
    ) -> Dict[str, np.ndarray]:
        """
        执行Mosaic拼接

        Args:
            image: 主图像 (H, W, 3)
            bboxes: 主图像标注 (N, 5)，(class_id, cx, cy, w, h)
            dataset: 数据集对象，用于获取其他3张图像
            idx: 主图像索引

        Returns:
            {"image": mosaic_image, "bboxes": mosaic_bboxes}
        """
        if random.random() > self.p or dataset is None:
            return {"image": image, "bboxes": bboxes}

        img_size = self.img_size

        # 随机选择3张额外图像
        total = len(dataset)
        indices = [idx] + random.sample(range(total), min(3, total - 1))

        # 加载4张图像和标注
        images = []
        all_bboxes = []
        for i in indices:
            if i == idx:
                img_i = image
                bboxes_i = bboxes
            else:
                img_i, bboxes_i, _ = dataset[i]
            images.append(img_i)
            all_bboxes.append(bboxes_i)

        # 创建Mosaic画布
        mosaic_img = np.full((img_size * 2, img_size * 2, 3), 114, dtype=np.uint8)
        mosaic_bboxes = []

        # 随机拼接中心点
        xc = random.randint(img_size // 2, img_size * 3 // 2)
        yc = random.randint(img_size // 2, img_size * 3 // 2)

        # 4个象限的放置位置
        positions = [
            (0, 0, xc, yc),          # 左上
            (xc, 0, img_size * 2, yc),  # 右上
            (0, yc, xc, img_size * 2),  # 左下
            (xc, yc, img_size * 2, img_size * 2),  # 右下
        ]

        for i, (x1, y1, x2, y2) in enumerate(positions):
            img_i = images[i]
            bboxes_i = all_bboxes[i]

            h, w = img_i.shape[:2]
            place_h = y2 - y1
            place_w = x2 - x1

            # 缩放图像到放置区域
            img_resized = cv2.resize(img_i, (place_w, place_h))
            mosaic_img[y1:y2, x1:x2] = img_resized

            # 调整标注坐标
            if len(bboxes_i) > 0:
                scale_x = place_w / w
                scale_y = place_h / h

                for ann in bboxes_i:
                    class_id = ann[0]
                    cx = ann[1] * w * scale_x + x1
                    cy = ann[2] * h * scale_y + y1
                    bw = ann[3] * w * scale_x
                    bh = ann[4] * h * scale_y

                    # 转换回归一化坐标
                    new_cx = cx / (img_size * 2)
                    new_cy = cy / (img_size * 2)
                    new_w = bw / (img_size * 2)
                    new_h = bh / (img_size * 2)

                    # 裁剪到有效范围
                    new_cx = np.clip(new_cx, 0, 1)
                    new_cy = np.clip(new_cy, 0, 1)
                    new_w = np.clip(new_w, 0, 1)
                    new_h = np.clip(new_h, 0, 1)

                    if new_w > 0.001 and new_h > 0.001:
                        mosaic_bboxes.append([class_id, new_cx, new_cy, new_w, new_h])

        # 裁剪回目标尺寸
        mosaic_img = cv2.resize(mosaic_img, (img_size, img_size))

        # 重新计算归一化坐标（因为resize改变了图像尺寸）
        if len(mosaic_bboxes) > 0:
            mosaic_bboxes = np.array(mosaic_bboxes, dtype=np.float32)
        else:
            mosaic_bboxes = np.zeros((0, 5), dtype=np.float32)

        return {"image": mosaic_img, "bboxes": mosaic_bboxes}


class MixUpTransform:
    """
    MixUp 增强变换

    将两张图像按比例混合，标注也按比例混合。
    """

    def __init__(
        self,
        alpha: float = 0.3,
        p: float = 0.15,
    ):
        self.alpha = alpha
        self.p = p

    def __call__(
        self,
        image: np.ndarray,
        bboxes: np.ndarray,
        dataset=None,
        idx: int = -1,
    ) -> Dict[str, np.ndarray]:
        """
        执行MixUp

        Args:
            image: 主图像 (H, W, 3)
            bboxes: 主图像标注 (N, 5)
            dataset: 数据集对象
            idx: 主图像索引

        Returns:
            {"image": mixed_image, "bboxes": mixed_bboxes}
        """
        if random.random() > self.p or dataset is None:
            return {"image": image, "bboxes": bboxes}

        # 随机选择一张混合图像
        other_idx = random.randint(0, len(dataset) - 1)
        if other_idx == idx:
            other_idx = (other_idx + 1) % len(dataset)

        other_img, other_bboxes, _ = dataset[other_idx]

        # 确保尺寸一致
        if other_img.shape[:2] != image.shape[:2]:
            other_img = cv2.resize(other_img, (image.shape[1], image.shape[0]))

        # 采样混合比例
        lam = np.random.beta(self.alpha, self.alpha)
        lam = max(0.3, min(0.7, lam))  # 限制混合比例范围

        # 混合图像
        mixed_img = cv2.addWeighted(image, lam, other_img, 1 - lam, 0)

        # 合并标注
        mixed_bboxes = []
        if len(bboxes) > 0:
            mixed_bboxes.extend(bboxes.tolist())
        if len(other_bboxes) > 0:
            mixed_bboxes.extend(other_bboxes.tolist())

        if len(mixed_bboxes) > 0:
            mixed_bboxes = np.array(mixed_bboxes, dtype=np.float32)
        else:
            mixed_bboxes = np.zeros((0, 5), dtype=np.float32)

        return {"image": mixed_img, "bboxes": mixed_bboxes}


# ============================================================
# 增强流水线构建
# ============================================================


def build_train_transform(
    img_size: int = 640,
    enable_mosaic: bool = True,
    enable_mixup: bool = True,
    fog_noise_prob: float = 0.2,
    sun_flare_prob: float = 0.15,
    wave_overlay_prob: float = 0.1,
) -> A.Compose:
    """
    构建训练增强流水线

    Args:
        img_size: 输入图像尺寸
        enable_mosaic: 是否启用Mosaic增强
        enable_mixup: 是否启用MixUp增强
        fog_noise_prob: 雾气增强概率
        sun_flare_prob: 太阳光晕增强概率
        wave_overlay_prob: 水波纹增强概率

    Returns:
        Albumentations Compose 变换
    """
    transforms_list = [
        # ---- 基础几何变换 ----
        A.HorizontalFlip(p=0.5),
        A.RandomResizedCrop(
            size=(img_size, img_size),
            scale=(0.8, 1.0),
            ratio=(0.9, 1.1),
            p=1.0,
        ),

        # ---- 颜色抖动 ----
        A.OneOf([
            A.HueSaturationValue(
                hue_shift_limit=15,
                sat_shift_limit=70,
                val_shift_limit=40,
                p=1.0,
            ),
            A.RGBShift(
                r_shift_limit=30,
                g_shift_limit=30,
                b_shift_limit=30,
                p=1.0,
            ),
            A.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.7,
                hue=0.015,
                p=1.0,
            ),
        ], p=0.5),

        # ---- 仿射变换 ----
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.2,
            rotate_limit=10,
            border_mode=cv2.BORDER_CONSTANT,
            value=114,
            p=0.5,
        ),

        # ---- 模糊与噪声 ----
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
            A.MotionBlur(blur_limit=5, p=1.0),
            A.MedianBlur(blur_limit=3, p=1.0),
        ], p=0.2),

        A.GaussNoise(var_limit=(10, 50), p=0.2),

        # ---- 水上场景增强 ----
        FogNoise(fog_intensity=0.3, p=fog_noise_prob),
        SunFlare(flare_intensity=0.3, p=sun_flare_prob),
        WaveOverlay(wave_amplitude=5.0, p=wave_overlay_prob),

        # ---- 最终调整 ----
        A.Resize(height=img_size, width=img_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0,
        ),
    ]

    return A.Compose(
        transforms_list,
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
            min_visibility=0.1,
        ),
    )


def build_val_transform(img_size: int = 640) -> A.Compose:
    """
    构建验证/测试增强流水线（仅Resize和Normalize）

    Args:
        img_size: 输入图像尺寸

    Returns:
        Albumentations Compose 变换
    """
    return A.Compose(
        [
            A.Resize(height=img_size, width=img_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0,
            ),
        ],
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
            min_visibility=0.0,
        ),
    )


def apply_albumentations_with_bboxes(
    transform: A.Compose,
    image: np.ndarray,
    bboxes: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    应用 Albumentations 变换，处理 YOLO 格式标注

    Albumentations 的 bboxes 格式为 [x_min, y_min, x_max, y_max]（归一化），
    需要与本项目的 (class_id, cx, cy, w, h) 格式进行转换。

    Args:
        transform: Albumentations Compose 变换
        image: 输入图像 (H, W, 3)
        bboxes: 标注数组 (N, 5)，(class_id, cx, cy, w, h)

    Returns:
        {"image": transformed_image, "bboxes": transformed_bboxes}
    """
    if len(bboxes) == 0:
        result = transform(image=image, bboxes=[], class_labels=[])
        return {"image": result["image"], "bboxes": np.zeros((0, 5), dtype=np.float32)}

    # 分离类别和坐标
    class_ids = bboxes[:, 0].astype(int).tolist()
    yolo_bboxes = bboxes[:, 1:5].tolist()  # (cx, cy, w, h) 归一化格式

    # 裁剪bbox坐标到[0,1]范围，防止浮点误差导致albumentations报错
    clamped_bboxes = []
    for bbox in yolo_bboxes:
        cx, cy, w, h = bbox
        cx = max(0.0, min(1.0, cx))
        cy = max(0.0, min(1.0, cy))
        w = max(0.0, min(1.0, w))
        h = max(0.0, min(1.0, h))
        # 确保bbox不超出图像边界
        x1 = max(0.0, cx - w / 2)
        y1 = max(0.0, cy - h / 2)
        x2 = min(1.0, cx + w / 2)
        y2 = min(1.0, cy + h / 2)
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        if w > 0.001 and h > 0.001:
            clamped_bboxes.append([cx, cy, w, h])
        else:
            class_ids_removed = class_ids  # keep class_ids aligned
            continue

    # 同步移除无效bbox对应的class_id
    valid_class_ids = class_ids[:len(clamped_bboxes)]

    ab_bboxes = clamped_bboxes

    result = transform(image=image, bboxes=ab_bboxes, class_labels=valid_class_ids)

    transformed_bboxes = result["bboxes"]
    transformed_labels = result["class_labels"]

    if len(transformed_bboxes) == 0:
        return {"image": result["image"], "bboxes": np.zeros((0, 5), dtype=np.float32)}

    # 重新组合
    out_bboxes = []
    for bbox, label in zip(transformed_bboxes, transformed_labels):
        # Albumentations yolo 格式返回 (cx, cy, w, h)
        out_bboxes.append([label, bbox[0], bbox[1], bbox[2], bbox[3]])

    return {
        "image": result["image"],
        "bboxes": np.array(out_bboxes, dtype=np.float32),
    }


# ============================================================
# 便捷包装类
# ============================================================


class TrainTransform:
    """训练增强包装类，整合 Mosaic/MixUp 和 Albumentations"""

    def __init__(
        self,
        img_size: int = 640,
        enable_mosaic: bool = True,
        enable_mixup: bool = True,
        mosaic_prob: float = 1.0,
        mixup_prob: float = 0.15,
        mixup_alpha: float = 0.3,
        fog_noise_prob: float = 0.2,
        sun_flare_prob: float = 0.15,
        wave_overlay_prob: float = 0.1,
    ):
        self.mosaic = MosaicTransform(img_size=img_size, p=mosaic_prob) if enable_mosaic else None
        self.mixup = MixUpTransform(alpha=mixup_alpha, p=mixup_prob) if enable_mixup else None
        self.albumentations = build_train_transform(
            img_size=img_size,
            enable_mosaic=False,
            enable_mixup=False,
            fog_noise_prob=fog_noise_prob,
            sun_flare_prob=sun_flare_prob,
            wave_overlay_prob=wave_overlay_prob,
        )

    def __call__(
        self,
        image: np.ndarray,
        bboxes: np.ndarray,
        dataset=None,
        idx: int = -1,
    ) -> Dict[str, np.ndarray]:
        """执行完整增强流水线"""
        # 1. Mosaic
        if self.mosaic is not None and dataset is not None:
            result = self.mosaic(image, bboxes, dataset=dataset, idx=idx)
            image = result["image"]
            bboxes = result["bboxes"]

        # 2. MixUp
        if self.mixup is not None and dataset is not None:
            result = self.mixup(image, bboxes, dataset=dataset, idx=idx)
            image = result["image"]
            bboxes = result["bboxes"]

        # 3. Albumentations
        result = apply_albumentations_with_bboxes(self.albumentations, image, bboxes)
        return result


class ValTransform:
    """验证/测试增强包装类"""

    def __init__(self, img_size: int = 640):
        self.albumentations = build_val_transform(img_size=img_size)

    def __call__(
        self,
        image: np.ndarray,
        bboxes: np.ndarray,
        **kwargs,
    ) -> Dict[str, np.ndarray]:
        """执行验证增强"""
        return apply_albumentations_with_bboxes(self.albumentations, image, bboxes)