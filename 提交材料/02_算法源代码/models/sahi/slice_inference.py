"""
SAHI切片辅助推理模块

实现Slicing Aided Hyper Inference（SAHI），
通过将大尺寸图像切片为固定大小的子图分别推理，
再将结果映射回原图坐标并合并，解决小目标检测问题。

核心流程:
    1. 图像切片（640×640，overlap=0.2）
    2. 各切片独立推理
    3. 坐标映射回原图
    4. 全局NMS合并结果（IoU阈值0.65）

支持通过配置开关启用/禁用SAHI。
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import numpy as np


class SAHIInference:
    """SAHI切片辅助推理模块

    对大尺寸图像进行切片推理，适用于小目标检测场景。
    当图像尺寸大于切片尺寸时，将图像切为多个重叠子图，
    分别推理后将结果映射回原图坐标并合并。

    Args:
        model: 检测模型（需支持__call__推理）
        slice_size: 切片大小，默认640
        overlap_ratio: 切片重叠比例，默认0.2
        iou_threshold: 全局NMS的IoU阈值，默认0.65
        conf_threshold: 置信度过滤阈值，默认0.25
        enabled: 是否启用SAHI，默认True

    Example:
        >>> model = YOLOv11WaterRescue()
        >>> sahi = SAHIInference(model, slice_size=640, overlap_ratio=0.2)
        >>> image = np.random.randint(0, 255, (1280, 1280, 3), dtype=np.uint8)
        >>> detections = sahi(image)
        >>> print(detections.shape)  # (N, 6): [x1, y1, x2, y2, conf, cls]
    """

    def __init__(
        self,
        model: nn.Module,
        slice_size: int = 640,
        overlap_ratio: float = 0.2,
        iou_threshold: float = 0.65,
        conf_threshold: float = 0.25,
        enabled: bool = True,
    ):
        self.model = model
        self.slice_size = slice_size
        self.overlap_ratio = overlap_ratio
        self.iou_threshold = iou_threshold
        self.conf_threshold = conf_threshold
        self.enabled = enabled

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """执行SAHI推理

        Args:
            image: 输入图像，形状 (H, W, 3)，BGR格式，uint8

        Returns:
            detections: 检测结果，形状 (N, 6) [x1, y1, x2, y2, conf, cls]
        """
        if not self.enabled:
            return self._full_inference(image)

        h, w = image.shape[:2]

        # 如果图像小于切片尺寸，直接全图推理
        if h <= self.slice_size and w <= self.slice_size:
            return self._full_inference(image)

        # 全图推理结果
        full_dets = self._full_inference(image)

        # 切片推理结果
        slice_dets = self._slice_inference(image)

        # 合并结果
        all_dets = self._merge_detections(full_dets, slice_dets)

        # 全局NMS
        final_dets = self._global_nms(all_dets, self.iou_threshold)

        return final_dets

    def _full_inference(self, image: np.ndarray) -> np.ndarray:
        """全图推理

        Args:
            image: 输入图像 (H, W, 3)

        Returns:
            检测结果 (N, 6)
        """
        tensor = self._preprocess(image)
        with torch.no_grad():
            results = self.model(tensor)
        detections = self._extract_detections(results)
        return detections

    def _slice_inference(self, image: np.ndarray) -> np.ndarray:
        """切片推理

        将图像切为多个重叠子图，分别推理后映射回原图坐标。

        Args:
            image: 输入图像 (H, W, 3)

        Returns:
            所有切片的检测结果（已映射到原图坐标），(N, 6)
        """
        h, w = image.shape[:2]
        all_detections = []

        # 计算切片步长
        stride = int(self.slice_size * (1 - self.overlap_ratio))

        # 生成切片坐标
        slices = self._generate_slices(h, w, stride)

        for (y_start, y_end, x_start, x_end) in slices:
            # 提取子图
            sub_image = image[y_start:y_end, x_start:x_end]

            # 如果子图小于切片尺寸，需要填充
            sub_h, sub_w = sub_image.shape[:2]
            if sub_h < self.slice_size or sub_w < self.slice_size:
                sub_image = self._pad_image(sub_image, self.slice_size)

            # 推理
            tensor = self._preprocess(sub_image)
            with torch.no_grad():
                results = self.model(tensor)

            # 提取检测结果
            detections = self._extract_detections(results)

            # 坐标映射回原图
            if len(detections) > 0:
                # 裁剪超出子图实际区域的检测框
                detections[:, 0] = detections[:, 0].clip(0, sub_w)
                detections[:, 1] = detections[:, 1].clip(0, sub_h)
                detections[:, 2] = detections[:, 2].clip(0, sub_w)
                detections[:, 3] = detections[:, 3].clip(0, sub_h)

                # 映射到原图坐标
                detections[:, 0] += x_start
                detections[:, 1] += y_start
                detections[:, 2] += x_start
                detections[:, 3] += y_start

                all_detections.append(detections)

        if all_detections:
            return np.concatenate(all_detections, axis=0)
        return np.zeros((0, 6))

    def _generate_slices(
        self, img_h: int, img_w: int, stride: int
    ) -> List[Tuple[int, int, int, int]]:
        """生成切片坐标列表

        Args:
            img_h: 图像高度
            img_w: 图像宽度
            stride: 切片步长

        Returns:
            切片坐标列表 [(y_start, y_end, x_start, x_end), ...]
        """
        slices = []

        for y_start in range(0, img_h, stride):
            y_end = min(y_start + self.slice_size, img_h)
            # 确保最后一个切片覆盖到图像底部
            if y_end == img_h and y_end - y_start < self.slice_size:
                y_start = max(0, img_h - self.slice_size)

            for x_start in range(0, img_w, stride):
                x_end = min(x_start + self.slice_size, img_w)
                # 确保最后一个切片覆盖到图像右侧
                if x_end == img_w and x_end - x_start < self.slice_size:
                    x_start = max(0, img_w - self.slice_size)

                # 避免重复切片
                slice_coord = (y_start, y_end, x_start, x_end)
                if slice_coord not in slices:
                    slices.append(slice_coord)

        return slices

    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        """图像预处理

        将numpy图像转换为模型输入张量。

        Args:
            image: 输入图像 (H, W, 3) BGR uint8

        Returns:
            预处理后的张量 (1, 3, 640, 640)
        """
        # BGR -> RGB
        img = image[:, :, ::-1].copy()

        # 归一化到 [0, 1]
        img = img.astype(np.float32) / 255.0

        # Resize到640x640（letterbox方式）
        h, w = img.shape[:2]
        scale = min(self.slice_size / h, self.slice_size / w)
        new_h, new_w = int(h * scale), int(w * scale)
        img_resized = self._resize(img, new_w, new_h)

        # Padding到640x640
        pad_img = np.full((self.slice_size, self.slice_size, 3), 114 / 255.0, dtype=np.float32)
        pad_img[:new_h, :new_w, :] = img_resized

        # HWC -> CHW
        img_tensor = torch.from_numpy(pad_img).permute(2, 0, 1).unsqueeze(0)

        return img_tensor

    @staticmethod
    def _resize(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        """简单双线性插值缩放

        Args:
            img: 输入图像 (H, W, C)
            target_w: 目标宽度
            target_h: 目标高度

        Returns:
            缩放后的图像
        """
        # 使用torch进行双线性插值
        tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
        tensor = torch.nn.functional.interpolate(
            tensor, size=(target_h, target_w), mode="bilinear", align_corners=False
        )
        return tensor.squeeze(0).permute(1, 2, 0).numpy()

    @staticmethod
    def _pad_image(image: np.ndarray, target_size: int) -> np.ndarray:
        """将图像填充到目标尺寸

        Args:
            image: 输入图像 (H, W, 3)
            target_size: 目标尺寸

        Returns:
            填充后的图像 (target_size, target_size, 3)
        """
        h, w = image.shape[:2]
        padded = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
        padded[:h, :w, :] = image
        return padded

    def _extract_detections(self, results: Dict) -> np.ndarray:
        """从模型输出中提取检测结果

        Args:
            results: 模型推理输出字典

        Returns:
            检测结果 (N, 6) [x1, y1, x2, y2, conf, cls]
        """
        if isinstance(results, dict) and "detections" in results:
            dets = results["detections"]
            if isinstance(dets, list) and len(dets) > 0:
                det = dets[0]  # 取batch中第一个
                if isinstance(det, torch.Tensor):
                    det = det.cpu().numpy()
                # 过滤低置信度
                if len(det) > 0:
                    mask = det[:, 4] > self.conf_threshold
                    return det[mask]
        return np.zeros((0, 6))

    def _merge_detections(
        self, full_dets: np.ndarray, slice_dets: np.ndarray
    ) -> np.ndarray:
        """合并全图推理和切片推理的结果

        Args:
            full_dets: 全图推理结果 (N1, 6)
            slice_dets: 切片推理结果 (N2, 6)

        Returns:
            合并后的结果 (N, 6)
        """
        all_dets = []
        if len(full_dets) > 0:
            all_dets.append(full_dets)
        if len(slice_dets) > 0:
            all_dets.append(slice_dets)

        if all_dets:
            return np.concatenate(all_dets, axis=0)
        return np.zeros((0, 6))

    def _global_nms(
        self, detections: np.ndarray, iou_threshold: float
    ) -> np.ndarray:
        """全局NMS合并重叠检测

        按类别分别执行NMS，去除重叠的检测框。

        Args:
            detections: 检测结果 (N, 6) [x1, y1, x2, y2, conf, cls]
            iou_threshold: IoU阈值

        Returns:
            NMS后的检测结果
        """
        if len(detections) == 0:
            return detections

        keep = []
        unique_classes = np.unique(detections[:, 5])

        for cls in unique_classes:
            cls_mask = detections[:, 5] == cls
            cls_dets = detections[cls_mask]

            # 按置信度排序
            order = cls_dets[:, 4].argsort()[::-1]
            cls_dets = cls_dets[order]

            while len(cls_dets) > 0:
                # 取最高分的检测
                best = cls_dets[0]
                keep.append(best)

                if len(cls_dets) == 1:
                    break

                # 计算IoU
                ious = self._compute_iou_array(best[:4], cls_dets[1:, :4])

                # 保留IoU低于阈值的
                mask = ious <= iou_threshold
                cls_dets = cls_dets[1:][mask]

        if keep:
            return np.stack(keep)
        return np.zeros((0, 6))

    @staticmethod
    def _compute_iou_array(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """计算一个框与多个框的IoU

        Args:
            box: 单个框 (4,) [x1, y1, x2, y2]
            boxes: 多个框 (N, 4) [x1, y1, x2, y2]

        Returns:
            IoU数组 (N,)
        """
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])

        inter = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
        area_box = (box[2] - box[0]) * (box[3] - box[1])
        area_boxes = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        union = area_box + area_boxes - inter + 1e-7

        return inter / union

    def predict(
        self,
        image: np.ndarray,
        enabled: Optional[bool] = None,
    ) -> np.ndarray:
        """预测接口（支持临时开关SAHI）

        Args:
            image: 输入图像 (H, W, 3) BGR
            enabled: 临时覆盖SAHI开关，None表示使用默认值

        Returns:
            检测结果 (N, 6) [x1, y1, x2, y2, conf, cls]
        """
        original_enabled = self.enabled
        if enabled is not None:
            self.enabled = enabled

        try:
            result = self(image)
        finally:
            self.enabled = original_enabled

        return result