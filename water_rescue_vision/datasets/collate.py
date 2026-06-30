"""
DataLoader collate 函数与分布式采样配置

实现：
- collate_fn：动态padding对齐不同大小的标注
- build_dataloader：构建分布式 DataLoader
- DistributedSampler 配置
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler


def collate_fn(
    batch: List[Tuple],
) -> Tuple[torch.Tensor, torch.Tensor, List[dict]]:
    """
    自定义 collate 函数，处理变长标注（动态padding）

    将一个batch中不同数量的标注对齐到相同长度，
    不足部分用零填充，并记录有效标注数量。

    Args:
        batch: [(image, annotations, meta), ...]
            - image: np.ndarray (H, W, 3) 或 torch.Tensor (3, H, W)
            - annotations: np.ndarray (N, 5) 或 torch.Tensor (N, 5)
            - meta: dict

    Returns:
        images: 图像张量 (B, 3, H, W)
        annotations: 标注张量 (B, max_N, 5)，不足部分用0填充
        meta_list: 元信息列表
    """
    images = []
    annotations = []
    meta_list = []

    # 找到最大标注数量
    max_num_ann = 0
    for img, ann, meta in batch:
        if isinstance(ann, np.ndarray):
            max_num_ann = max(max_num_ann, ann.shape[0])
        elif isinstance(ann, torch.Tensor):
            max_num_ann = max(max_num_ann, ann.shape[0])
        else:
            max_num_ann = max(max_num_ann, 0)

    # 处理每个样本
    for img, ann, meta in batch:
        # ---- 处理图像 ----
        if isinstance(img, np.ndarray):
            # HWC -> CHW, 归一化到 [0, 1]
            if img.ndim == 3 and img.shape[2] == 3:
                img_t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            else:
                img_t = torch.from_numpy(img).float()
        elif isinstance(img, torch.Tensor):
            img_t = img
        else:
            raise TypeError(f"不支持的图像类型: {type(img)}")
        images.append(img_t)

        # ---- 处理标注（动态padding）----
        if isinstance(ann, np.ndarray):
            ann_t = torch.from_numpy(ann).float()
        elif isinstance(ann, torch.Tensor):
            ann_t = ann.float()
        else:
            ann_t = torch.zeros((0, 5), dtype=torch.float32)

        # 记录有效标注数量到meta
        num_valid = ann_t.shape[0]
        if isinstance(meta, dict):
            meta["num_valid_ann"] = num_valid

        # 动态padding
        if ann_t.shape[0] < max_num_ann:
            pad_size = max_num_ann - ann_t.shape[0]
            padding = torch.zeros((pad_size, 5), dtype=torch.float32)
            ann_padded = torch.cat([ann_t, padding], dim=0)
        else:
            ann_padded = ann_t
        annotations.append(ann_padded)

        meta_list.append(meta)

    # 堆叠为batch张量
    images_tensor = torch.stack(images, dim=0)  # (B, 3, H, W)
    annotations_tensor = torch.stack(annotations, dim=0)  # (B, max_N, 5)

    return images_tensor, annotations_tensor, meta_list


def collate_fn_with_masks(
    batch: List[Tuple],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[dict]]:
    """
    带有效标注mask的collate函数

    额外返回一个mask张量，标记哪些标注是有效的（非padding）。

    Args:
        batch: [(image, annotations, meta), ...]

    Returns:
        images: 图像张量 (B, 3, H, W)
        annotations: 标注张量 (B, max_N, 5)
        ann_masks: 有效标注mask (B, max_N)，1=有效，0=padding
        meta_list: 元信息列表
    """
    images_tensor, annotations_tensor, meta_list = collate_fn(batch)

    # 构建mask
    B, max_N, _ = annotations_tensor.shape
    ann_masks = torch.zeros((B, max_N), dtype=torch.float32)

    for i, meta in enumerate(meta_list):
        num_valid = meta.get("num_valid_ann", 0)
        if num_valid > 0:
            ann_masks[i, :num_valid] = 1.0

    return images_tensor, annotations_tensor, ann_masks, meta_list


def build_dataloader(
    dataset: Dataset,
    batch_size: int = 16,
    num_workers: int = 8,
    shuffle: bool = True,
    pin_memory: bool = True,
    drop_last: bool = False,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
    use_mask: bool = False,
    seed: int = 42,
    persistent_workers: bool = True,
    prefetch_factor: int = 4,
) -> DataLoader:
    """
    构建 DataLoader，支持分布式训练

    Args:
        dataset: 数据集对象
        batch_size: 每GPU批大小
        num_workers: 数据加载线程数
        shuffle: 是否打乱数据（分布式模式下由sampler控制）
        pin_memory: 是否锁页内存
        drop_last: 是否丢弃最后不完整的batch
        distributed: 是否启用分布式训练
        rank: 当前进程rank
        world_size: 总进程数
        use_mask: 是否使用带mask的collate函数
        seed: 随机种子
        persistent_workers: 是否保持worker进程存活
        prefetch_factor: 每个worker预取的batch数

    Returns:
        DataLoader 对象
    """
    # 选择collate函数
    _collate = collate_fn_with_masks if use_mask else collate_fn

    # 分布式采样器
    sampler = None
    if distributed:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
        )
        # 分布式模式下由sampler控制shuffle
        shuffle = False

    # 构建DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=_collate,
        sampler=sampler,
        persistent_workers=persistent_workers if num_workers > 0 else False,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
    )

    # 将sampler附加到dataloader上，方便外部访问
    dataloader._sampler_ref = sampler

    return dataloader


def set_epoch_for_dataloader(dataloader: DataLoader, epoch: int) -> None:
    """
    设置 DistributedSampler 的 epoch，确保每个 epoch 数据打乱不同

    在分布式训练中，每个 epoch 开始时必须调用此函数。

    Args:
        dataloader: DataLoader 对象
        epoch: 当前 epoch
    """
    if hasattr(dataloader, "sampler") and isinstance(
        dataloader.sampler, DistributedSampler
    ):
        dataloader.sampler.set_epoch(epoch)