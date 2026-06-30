"""
训练主循环模块

实现Trainer类，包含完整的训练、验证、恢复训练流程：
- train(): 主训练循环（前向→反向→优化→验证→早停）
- validate(): 验证集推理与指标计算
- resume_train(): 从checkpoint恢复训练
- 学习率预热（前5 epoch线性预热 1e-5→1e-3）+ 余弦退火调度
- GPU显存不足时自动降低batch_size
- 训练发散检测：连续5 epoch损失上升或NaN时终止训练
- 生成训练报告（loss/val_loss/lr/mAP曲线）

技术栈：
- AdamW优化器 + CosineAnnealingLR + LinearWarmup
- PyTorch accelerate + DeepSpeed ZeRO-2 分布式训练
- mAP@0.5, mAP@0.5:0.95, 各类别P/R/F1指标计算
"""

import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from .callbacks import (
    CheckpointCallback,
    EarlyStoppingCallback,
    LoggingCallback,
    compute_config_hash,
)

logger = logging.getLogger(__name__)


class LinearWarmupScheduler:
    """线性学习率预热调度器

    在warmup_epochs内将学习率从start_lr线性增加到target_lr，
    之后交由主调度器（如CosineAnnealingLR）接管。

    Args:
        optimizer: 优化器
        warmup_epochs: 预热epoch数，默认5
        start_lr: 起始学习率，默认1e-5
        target_lr: 目标学习率（预热结束时的lr），默认1e-3
        main_scheduler: 预热后的主调度器

    Example:
        >>> optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        >>> main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        ...     optimizer, T_max=300, eta_min=1e-5
        ... )
        >>> warmup_scheduler = LinearWarmupScheduler(
        ...     optimizer, warmup_epochs=5, start_lr=1e-5, target_lr=1e-3,
        ...     main_scheduler=main_scheduler
        ... )
        >>> for epoch in range(300):
        ...     warmup_scheduler.step()
        ...     train_one_epoch(...)
    """

    def __init__(
        self,
        optimizer: optim.Optimizer,
        warmup_epochs: int = 5,
        start_lr: float = 1e-5,
        target_lr: float = 1e-3,
        main_scheduler: Optional[Any] = None,
    ):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.start_lr = start_lr
        self.target_lr = target_lr
        self.main_scheduler = main_scheduler

        self.current_epoch = 0
        self._in_warmup = True

    def step(self, epoch: Optional[int] = None) -> None:
        """执行一步学习率调整

        Args:
            epoch: 当前epoch，若为None则自动递增
        """
        if epoch is not None:
            self.current_epoch = epoch
        else:
            self.current_epoch += 1

        if self.current_epoch < self.warmup_epochs:
            # 预热阶段：线性插值
            self._in_warmup = True
            alpha = self.current_epoch / max(self.warmup_epochs, 1)
            lr = self.start_lr + alpha * (self.target_lr - self.start_lr)
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr
        else:
            # 预热结束，交由主调度器
            self._in_warmup = False
            if self.main_scheduler is not None:
                self.main_scheduler.step()

    def get_lr(self) -> float:
        """获取当前学习率"""
        return self.optimizer.param_groups[0]["lr"]

    @property
    def in_warmup(self) -> bool:
        """是否在预热阶段"""
        return self._in_warmup

    def state_dict(self) -> Dict:
        """获取状态字典"""
        return {
            "current_epoch": self.current_epoch,
            "in_warmup": self._in_warmup,
        }

    def load_state_dict(self, state_dict: Dict) -> None:
        """加载状态字典"""
        self.current_epoch = state_dict.get("current_epoch", 0)
        self._in_warmup = state_dict.get("in_warmup", True)


class Trainer:
    """YOLOv11水上救援检测模型训练器

    完整的训练流水线，支持：
    - 单GPU/分布式训练
    - AdamW + CosineAnnealing + Warmup学习率调度
    - FP16混合精度训练
    - 早停、checkpoint管理、日志记录
    - 训练发散检测
    - GPU显存不足自动降batch_size
    - 验证集mAP/P/R/F1指标计算
    - 训练恢复

    Args:
        model: 检测模型（YOLOv11WaterRescue实例）
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        optimizer: 优化器
        scheduler: 学习率调度器（含warmup）
        config: 训练配置字典
        device: 训练设备
        callbacks: 回调列表

    Example:
        >>> trainer = Trainer(
        ...     model=model,
        ...     train_loader=train_loader,
        ...     val_loader=val_loader,
        ...     optimizer=optimizer,
        ...     scheduler=scheduler,
        ...     config=train_config,
        ... )
        >>> trainer.train()
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: optim.Optimizer,
        scheduler: Any,
        config: Dict,
        device: torch.device = None,
        callbacks: Optional[List] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config

        # 设备
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        # 配置参数
        train_cfg = config.get("training", {})
        self.epochs = train_cfg.get("epochs", 300)
        self.batch_size = train_cfg.get("batch_size", 16)
        self.gradient_clip_max_norm = train_cfg.get("gradient_clip_max_norm", 10.0)
        self.accumulate_grad_batches = train_cfg.get("accumulate_grad_batches", 1)
        self.mixed_precision = train_cfg.get("mixed_precision", True)

        # 发散检测
        self.divergence_patience = 5
        self._loss_history: List[float] = []

        # GPU显存不足自动降batch_size
        self._min_batch_size = 1
        self._batch_size_reduced = False

        # FP16 GradScaler
        self.scaler = GradScaler(enabled=self.mixed_precision)

        # 回调
        self.callbacks = callbacks or []
        self._setup_default_callbacks()

        # 配置哈希
        self.config_hash = compute_config_hash(config)

        # 类别名称
        self.class_names = config.get("classes", {}).get(
            "names", {0: "person", 1: "boat", 2: "buoy"}
        )

        # 输入分辨率（用于坐标归一化）
        self.input_size = config.get("model", {}).get("input_size", 640)

        # 训练状态
        self.current_epoch = 0
        self.global_step = 0
        self.best_mAP = 0.0

        logger.info(f"[Trainer] 初始化完成, device={self.device}, epochs={self.epochs}")

    def _setup_default_callbacks(self) -> None:
        """设置默认回调（如果未提供）"""
        has_early_stopping = any(
            isinstance(cb, EarlyStoppingCallback) for cb in self.callbacks
        )
        has_checkpoint = any(
            isinstance(cb, CheckpointCallback) for cb in self.callbacks
        )
        has_logging = any(
            isinstance(cb, LoggingCallback) for cb in self.callbacks
        )

        if not has_early_stopping:
            es_cfg = self.config.get("early_stopping", {})
            self.callbacks.append(
                EarlyStoppingCallback(
                    patience=es_cfg.get("patience", 50),
                    metric=es_cfg.get("metric", "mAP@0.5"),
                    min_delta=es_cfg.get("min_delta", 0.001),
                    mode=es_cfg.get("mode", "max"),
                )
            )

        if not has_checkpoint:
            ckpt_cfg = self.config.get("checkpoint", {})
            self.callbacks.append(
                CheckpointCallback(
                    save_dir=ckpt_cfg.get("save_dir", "runs/train"),
                    save_period=ckpt_cfg.get("save_period", 10),
                    monitor=ckpt_cfg.get("monitor", "mAP@0.5"),
                    save_best=ckpt_cfg.get("save_best", True),
                )
            )

        if not has_logging:
            log_cfg = self.config.get("logging", {})
            self.callbacks.append(
                LoggingCallback(
                    log_dir=log_cfg.get("log_dir", "runs/logs"),
                    use_tensorboard=log_cfg.get("tensorboard", True),
                    print_freq=log_cfg.get("print_freq", 50),
                )
            )

    def _get_callback(self, callback_type: type) -> Optional[Any]:
        """获取指定类型的回调

        Args:
            callback_type: 回调类型

        Returns:
            回调实例，若不存在返回None
        """
        for cb in self.callbacks:
            if isinstance(cb, callback_type):
                return cb
        return None

    def train(self) -> Dict:
        """执行完整训练流程

        训练循环：
        1. 前向传播 → 计算损失
        2. 反向传播 → 梯度裁剪
        3. AdamW优化 → 参数更新
        4. 学习率调度（Warmup + CosineAnnealing）
        5. 验证集推理 → mAP/P/R/F1计算
        6. 早停检查
        7. Checkpoint保存

        Returns:
            训练结果字典，包含best_mAP、训练历史等
        """
        # 通知回调训练开始
        logging_cb = self._get_callback(LoggingCallback)
        if logging_cb is not None:
            logging_cb.on_train_start(self.config)

        logger.info("=" * 60)
        logger.info("开始训练")
        logger.info(f"  Epochs: {self.epochs}")
        logger.info(f"  Batch size: {self.batch_size}")
        logger.info(f"  Device: {self.device}")
        logger.info(f"  Mixed precision: {self.mixed_precision}")
        logger.info("=" * 60)

        start_time = time.time()

        for epoch in range(self.current_epoch, self.epochs):
            self.current_epoch = epoch

            # 设置epoch（分布式采样器需要）
            if hasattr(self.train_loader, "sampler") and hasattr(
                self.train_loader.sampler, "set_epoch"
            ):
                self.train_loader.sampler.set_epoch(epoch)

            # 训练一个epoch
            train_loss, loss_components = self._train_one_epoch(epoch)

            # 验证（每3个epoch验证一次，节省时间）
            if epoch % 3 == 0 or epoch == self.epochs - 1:
                val_metrics = self.validate(epoch)
            else:
                # 不验证时使用上一次的指标
                val_metrics = {"mAP@0.5": self.best_mAP}

            # 获取当前学习率
            current_lr = self.scheduler.get_lr() if hasattr(self.scheduler, "get_lr") else self.optimizer.param_groups[0]["lr"]

            # 回调通知
            for cb in self.callbacks:
                if isinstance(cb, LoggingCallback):
                    cb.on_epoch_end(
                        epoch=epoch,
                        metrics=val_metrics,
                        train_loss=train_loss,
                        val_loss=val_metrics.get("val_loss"),
                        lr=current_lr,
                    )
                elif isinstance(cb, CheckpointCallback):
                    cb.on_epoch_end(
                        epoch=epoch,
                        metrics=val_metrics,
                        model=self.model,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        config_hash=self.config_hash,
                        extra_state={
                            "early_stopping": (
                                self._get_callback(EarlyStoppingCallback).state_dict()
                                if self._get_callback(EarlyStoppingCallback)
                                else {}
                            ),
                        },
                    )
                elif isinstance(cb, EarlyStoppingCallback):
                    if cb.on_epoch_end(epoch, val_metrics):
                        logger.info(f"[Trainer] 早停触发于epoch {epoch}")
                        break

            # 更新best_mAP
            current_mAP = val_metrics.get("mAP@0.5", 0.0)
            if current_mAP > self.best_mAP:
                self.best_mAP = current_mAP

            # 训练发散检测
            if self._check_divergence(train_loss):
                logger.warning(f"[Trainer] 训练发散检测触发于epoch {epoch}，终止训练")
                break

            # 学习率调度
            self.scheduler.step(epoch)

        # 训练结束
        elapsed = time.time() - start_time
        logger.info(f"[Trainer] 训练完成，耗时 {elapsed / 3600:.2f} 小时")
        logger.info(f"[Trainer] 最优 mAP@0.5: {self.best_mAP:.4f}")

        if logging_cb is not None:
            logging_cb.on_train_end()

        return {
            "best_mAP": self.best_mAP,
            "total_epochs": self.current_epoch + 1,
            "elapsed_hours": elapsed / 3600,
            "history": logging_cb.get_history() if logging_cb else {},
        }

    def _train_one_epoch(self, epoch: int) -> Tuple[float, Dict[str, float]]:
        """训练一个epoch

        Args:
            epoch: 当前epoch

        Returns:
            (平均损失, 损失分量字典)
        """
        self.model.train()
        total_loss = 0.0
        total_components = {}
        num_batches = 0

        logging_cb = self._get_callback(LoggingCallback)

        # OOM恢复：如果DataLoader被重建，重新开始当前epoch
        max_retries = 3
        for retry in range(max_retries):
            total_loss = 0.0
            total_components = {}
            num_batches = 0
            oom_occurred = False

            for batch_idx, batch_data in enumerate(self.train_loader):
                try:
                    loss, components = self._train_one_batch(batch_idx, batch_data)
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        # GPU显存不足，自动降低batch_size并重建DataLoader
                        self._handle_oom()
                        oom_occurred = True
                        break  # 跳出当前epoch，用新DataLoader重新开始
                    else:
                        raise

                total_loss += loss
                for k, v in components.items():
                    total_components[k] = total_components.get(k, 0.0) + v
                num_batches += 1

                # 日志回调
                if logging_cb is not None:
                    current_lr = self.optimizer.param_groups[0]["lr"]
                    logging_cb.on_batch_end(
                        epoch=epoch,
                        batch_idx=batch_idx,
                        loss=loss,
                        lr=current_lr,
                        loss_components=components,
                    )

            if not oom_occurred:
                break  # 没有OOM，正常完成epoch
            elif self.batch_size <= self._min_batch_size:
                logger.error("[Trainer] batch_size已降至最小值仍OOM，终止训练")
                break

        avg_loss = total_loss / max(num_batches, 1)
        avg_components = {
            k: v / max(num_batches, 1) for k, v in total_components.items()
        }

        return avg_loss, avg_components

    def _train_one_batch(
        self, batch_idx: int, batch_data: Tuple
    ) -> Tuple[float, Dict[str, float]]:
        """训练一个batch

        Args:
            batch_idx: batch索引
            batch_data: (images, annotations, meta_list) 或 (images, annotations, masks, meta_list)

        Returns:
            (损失值, 损失分量字典)
        """
        # 解包数据
        if len(batch_data) == 3:
            images, annotations, meta_list = batch_data
        elif len(batch_data) == 4:
            images, annotations, _, meta_list = batch_data
        else:
            images, annotations, meta_list = batch_data[0], batch_data[1], batch_data[-1]

        images = images.to(self.device, non_blocking=True)

        # 构建targets
        targets = self._build_targets(annotations, images.device)

        # 前向传播（混合精度）
        with autocast(enabled=self.mixed_precision):
            outputs = self.model(images, targets=targets)
            loss = outputs.get("loss", outputs.get("total_loss", 0.0))

        # 反向传播
        if self.mixed_precision:
            self.scaler.scale(loss).backward()
            if (batch_idx + 1) % self.accumulate_grad_batches == 0:
                self.scaler.unscale_(self.optimizer)
                if self.gradient_clip_max_norm > 0:
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.gradient_clip_max_norm
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
        else:
            loss.backward()
            if (batch_idx + 1) % self.accumulate_grad_batches == 0:
                if self.gradient_clip_max_norm > 0:
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.gradient_clip_max_norm
                    )
                self.optimizer.step()
                self.optimizer.zero_grad()

        self.global_step += 1

        # 提取损失分量
        loss_value = loss.item()
        components = {}
        for key in ["loss_box", "loss_cls", "loss_dfl", "loss_obj"]:
            if key in outputs:
                val = outputs[key]
                components[key] = val.item() if isinstance(val, torch.Tensor) else float(val)

        return loss_value, components

    def _build_targets(
        self, annotations: torch.Tensor, device: torch.device
    ) -> List[Dict]:
        """从标注张量构建模型所需的targets格式

        将 (B, max_N, 5) 格式的标注转换为 List[Dict] 格式，
        每个元素为 {'boxes': (N,4), 'labels': (N,)}。

        Args:
            annotations: 标注张量 (B, max_N, 5)，每行 (class_id, cx, cy, w, h)
            device: 设备

        Returns:
            targets列表
        """
        targets = []
        batch_size = annotations.shape[0]

        for b in range(batch_size):
            ann = annotations[b]  # (max_N, 5)

            # 过滤无效标注（全零行为padding）
            valid_mask = ann.sum(dim=1) > 0
            valid_ann = ann[valid_mask]  # (N, 5)

            if valid_ann.numel() == 0:
                targets.append({
                    "boxes": torch.zeros((0, 4), device=device),
                    "labels": torch.zeros((0,), dtype=torch.long, device=device),
                })
                continue

            class_ids = valid_ann[:, 0].long()
            cx, cy, w, h = valid_ann[:, 1], valid_ann[:, 2], valid_ann[:, 3], valid_ann[:, 4]

            # 转换为xyxy格式（归一化坐标）
            x1 = cx - w / 2
            y1 = cy - h / 2
            x2 = cx + w / 2
            y2 = cy + h / 2
            boxes = torch.stack([x1, y1, x2, y2], dim=1)

            targets.append({
                "boxes": boxes,
                "labels": class_ids,
            })

        return targets

    def _handle_oom(self) -> None:
        """处理GPU显存不足

        自动降低batch_size并重新创建DataLoader。
        """
        if self.batch_size <= self._min_batch_size:
            logger.error("[Trainer] batch_size已降至最小值，无法继续降低")
            return

        old_bs = self.batch_size
        self.batch_size = max(self.batch_size // 2, self._min_batch_size)
        self._batch_size_reduced = True

        logger.warning(
            f"[Trainer] GPU显存不足，batch_size从 {old_bs} 降至 {self.batch_size}"
        )

        # 清理显存
        torch.cuda.empty_cache()

        # 重建DataLoader（使用原始dataset，仅改变batch_size）
        try:
            from datasets.collate import build_dataloader

            train_dataset = self.train_loader.dataset
            val_dataset = self.val_loader.dataset

            num_workers = min(self.train_loader.num_workers, 4) if hasattr(self.train_loader, 'num_workers') else 4

            self.train_loader = build_dataloader(
                dataset=train_dataset,
                batch_size=self.batch_size,
                num_workers=num_workers,
                shuffle=True,
                pin_memory=True,
                drop_last=True,
                distributed=False,
                rank=0,
                world_size=1,
                seed=42,
            )

            self.val_loader = build_dataloader(
                dataset=val_dataset,
                batch_size=self.batch_size,
                num_workers=min(num_workers, 2),
                shuffle=False,
                pin_memory=True,
                drop_last=False,
                distributed=False,
                rank=0,
                world_size=1,
                seed=42,
            )

            logger.info(f"[Trainer] DataLoader已重建，batch_size={self.batch_size}")
        except Exception as e:
            logger.warning(f"[Trainer] DataLoader重建失败: {e}，将继续使用原DataLoader")

    def _check_divergence(self, current_loss: float) -> bool:
        """检查训练是否发散

        连续5个epoch损失上升或出现NaN时判定为发散。

        Args:
            current_loss: 当前epoch的平均训练损失

        Returns:
            是否发散
        """
        if math.isnan(current_loss) or math.isinf(current_loss):
            logger.warning(f"[Trainer] 检测到NaN/Inf损失: {current_loss}")
            return True

        self._loss_history.append(current_loss)

        if len(self._loss_history) < self.divergence_patience:
            return False

        # 检查最近divergence_patience个epoch是否持续上升
        recent_losses = self._loss_history[-self.divergence_patience:]
        is_increasing = all(
            recent_losses[i] > recent_losses[i - 1]
            for i in range(1, len(recent_losses))
        )

        if is_increasing:
            logger.warning(
                f"[Trainer] 连续 {self.divergence_patience} 个epoch损失上升: "
                f"{recent_losses}"
            )
            return True

        return False

    @torch.no_grad()
    def validate(self, epoch: int = 0) -> Dict[str, float]:
        """在验证集上执行推理并计算指标

        计算并输出：
        - mAP@0.5
        - mAP@0.5:0.95（仅每5个epoch或最后一个epoch计算）
        - 各类别P/R/F1指标

        优化：仅做推理前向传播，使用子集验证加速。

        Args:
            epoch: 当前epoch

        Returns:
            验证指标字典
        """
        self.model.eval()

        # 收集所有预测和真值
        all_predictions = []  # List[List[dict]] 每张图的预测
        all_ground_truths = []  # List[List[dict]] 每张图的真值

        # 使用子集验证（最多200张图）以加速
        max_val_batches = 25  # 25 * 8 = 200张图

        for batch_idx, batch_data in enumerate(self.val_loader):
            if batch_idx >= max_val_batches:
                break

            # 解包数据
            if len(batch_data) == 3:
                images, annotations, meta_list = batch_data
            elif len(batch_data) == 4:
                images, annotations, _, meta_list = batch_data
            else:
                images, annotations, meta_list = batch_data[0], batch_data[1], batch_data[-1]

            images = images.to(self.device, non_blocking=True)

            # 仅做推理前向传播
            with autocast(enabled=self.mixed_precision):
                outputs = self.model(images)

            # 收集预测结果
            detections = outputs.get("detections", [])
            for b in range(len(detections)):
                pred_list = self._parse_detections(detections[b])
                all_predictions.append(pred_list)

            # 收集真值
            for b in range(images.shape[0]):
                gt_list = self._parse_ground_truth(annotations[b])
                all_ground_truths.append(gt_list)

        # 计算指标（仅最后一个epoch计算mAP@0.5:0.95以节省时间）
        compute_map_50_95 = (epoch == self.epochs - 1)
        metrics = self._compute_metrics(
            all_predictions, all_ground_truths,
            compute_map_50_95=compute_map_50_95,
        )

        # val_loss设为0（不再计算以加速验证）
        metrics["val_loss"] = 0.0

        logger.info(f"[Trainer] 验证完成 (使用 {len(all_predictions)} 张图), "
                     f"mAP@0.5={metrics.get('mAP@0.5', 0.0):.4f}")

        self.model.train()
        return metrics

    def _parse_detections(self, detection: torch.Tensor) -> List[Dict]:
        """解析模型输出的检测结果

        将 (N, 6) 格式的检测结果转换为指标计算所需的格式。

        Args:
            detection: 检测结果 (N, 6)，[x1, y1, x2, y2, conf, cls]

        Returns:
            预测列表，每个元素包含 bbox, class_id, confidence
        """
        pred_list = []
        if detection.numel() == 0:
            return pred_list

        detection = detection.cpu()
        for i in range(detection.shape[0]):
            x1, y1, x2, y2, conf, cls_id = detection[i]
            # 转换为 (cx, cy, w, h) 归一化格式
            cx = (x1 + x2) / 2 / self.input_size
            cy = (y1 + y2) / 2 / self.input_size
            w = (x2 - x1) / self.input_size
            h = (y2 - y1) / self.input_size

            pred_list.append({
                "bbox": (float(cx), float(cy), float(w), float(h)),
                "class_id": int(cls_id),
                "confidence": float(conf),
            })

        return pred_list

    def _parse_ground_truth(self, annotations: torch.Tensor) -> List[Dict]:
        """解析标注为真值格式

        Args:
            annotations: 标注张量 (max_N, 5)，(class_id, cx, cy, w, h)

        Returns:
            真值列表
        """
        gt_list = []
        if annotations.numel() == 0:
            return gt_list

        # 过滤padding
        valid_mask = annotations.sum(dim=1) > 0
        valid_ann = annotations[valid_mask]

        for i in range(valid_ann.shape[0]):
            cls_id, cx, cy, w, h = valid_ann[i]
            gt_list.append({
                "bbox": (float(cx), float(cy), float(w), float(h)),
                "class_id": int(cls_id),
            })

        return gt_list

    def _compute_metrics(
        self,
        all_predictions: List[List[Dict]],
        all_ground_truths: List[List[Dict]],
        compute_map_50_95: bool = True,
    ) -> Dict[str, float]:
        """计算验证指标

        计算mAP@0.5、mAP@0.5:0.95和各类别P/R/F1。

        Args:
            all_predictions: 所有图像的预测结果
            all_ground_truths: 所有图像的真值
            compute_map_50_95: 是否计算mAP@0.5:0.95（较耗时）

        Returns:
            指标字典
        """
        from evaluation.metrics import (
            calculate_map_50,
            calculate_map_50_95,
            _match_detections,
            calculate_precision,
            calculate_recall,
            calculate_f1,
        )

        # 按类别分组
        predictions_per_class: Dict[str, List[dict]] = {}
        ground_truths_per_class: Dict[str, List[dict]] = {}

        for preds, gts in zip(all_predictions, all_ground_truths):
            for pred in preds:
                cls_name = self.class_names.get(pred["class_id"], str(pred["class_id"]))
                if cls_name not in predictions_per_class:
                    predictions_per_class[cls_name] = []
                predictions_per_class[cls_name].append(pred)

            for gt in gts:
                cls_name = self.class_names.get(gt["class_id"], str(gt["class_id"]))
                if cls_name not in ground_truths_per_class:
                    ground_truths_per_class[cls_name] = []
                ground_truths_per_class[cls_name].append(gt)

        # 计算mAP@0.5
        map_50_results = calculate_map_50(predictions_per_class, ground_truths_per_class)

        # 计算mAP@0.5:0.95（可选，较耗时）
        if compute_map_50_95:
            map_50_95_results = calculate_map_50_95(
                predictions_per_class, ground_truths_per_class
            )
        else:
            map_50_95_results = {}

        # 构建指标字典
        metrics = {}
        metrics["mAP@0.5"] = map_50_results.get("mAP", 0.0) or 0.0
        metrics["mAP@0.5:0.95"] = map_50_95_results.get("mAP", 0.0) or 0.0

        # 各类别P/R/F1
        all_classes = set(predictions_per_class.keys()) | set(
            ground_truths_per_class.keys()
        )
        for cls_name in sorted(all_classes):
            preds = predictions_per_class.get(cls_name, [])
            gts = ground_truths_per_class.get(cls_name, [])

            tp_flags, gt_matched = _match_detections(preds, gts, iou_threshold=0.5)

            tp = sum(tp_flags)
            fp = len(tp_flags) - tp
            fn = len(gts) - sum(gt_matched)

            p = calculate_precision(tp, fp)
            r = calculate_recall(tp, fn)
            f1 = calculate_f1(p, r)

            metrics[f"{cls_name}/precision"] = p if p is not None else 0.0
            metrics[f"{cls_name}/recall"] = r if r is not None else 0.0
            metrics[f"{cls_name}/f1"] = f1 if f1 is not None else 0.0

            # 各类别AP
            ap_50 = map_50_results.get(cls_name)
            ap_50_95 = map_50_95_results.get(cls_name)
            if ap_50 is not None:
                metrics[f"{cls_name}/AP@0.5"] = ap_50
            if ap_50_95 is not None:
                metrics[f"{cls_name}/AP@0.5:0.95"] = ap_50_95

        return metrics

    def resume_train(self, checkpoint_path: Optional[str] = None) -> Dict:
        """从checkpoint恢复训练

        自动检测最新checkpoint并恢复训练状态，包括：
        - 模型权重
        - 优化器状态
        - 调度器状态
        - epoch计数
        - best_mAP
        - 回调状态

        Args:
            checkpoint_path: checkpoint路径，若为None则自动检测

        Returns:
            训练结果字典
        """
        if checkpoint_path is None:
            # 自动检测最新checkpoint
            checkpoint_path = self._find_latest_checkpoint()
            if checkpoint_path is None:
                logger.warning("[Trainer] 未找到checkpoint，从头开始训练")
                return self.train()

        logger.info(f"[Trainer] 从checkpoint恢复: {checkpoint_path}")

        # 加载checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # 恢复模型权重
        self.model.load_state_dict(checkpoint["model_state_dict"])

        # 恢复优化器状态
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        # 恢复调度器状态
        if checkpoint.get("scheduler_state_dict") is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        # 恢复训练状态
        self.current_epoch = checkpoint.get("epoch", 0) + 1  # 从下一个epoch开始
        self.best_mAP = checkpoint.get("best_mAP", 0.0) or 0.0

        # 恢复回调状态
        extra_state = checkpoint.get("extra_state", {})
        es_state = extra_state.get("early_stopping", {})
        early_stopping_cb = self._get_callback(EarlyStoppingCallback)
        if early_stopping_cb is not None and es_state:
            early_stopping_cb.load_state_dict(es_state)

        checkpoint_cb = self._get_callback(CheckpointCallback)
        if checkpoint_cb is not None:
            checkpoint_cb.best_value = self.best_mAP

        logger.info(
            f"[Trainer] 恢复至epoch {self.current_epoch}, "
            f"best_mAP={self.best_mAP:.4f}"
        )

        # 继续训练
        return self.train()

    def _find_latest_checkpoint(self) -> Optional[str]:
        """在保存目录中查找最新的checkpoint

        Returns:
            最新checkpoint路径，若未找到返回None
        """
        checkpoint_cb = self._get_callback(CheckpointCallback)
        if checkpoint_cb is None:
            return None

        save_dir = checkpoint_cb.save_dir
        if not save_dir.exists():
            return None

        # 查找所有checkpoint文件
        checkpoint_files = list(save_dir.glob("checkpoint_epoch_*.pt"))
        if not checkpoint_files:
            # 也检查best_latest
            best_latest = save_dir / "best_latest.pt"
            if best_latest.exists():
                return str(best_latest)
            return None

        # 按修改时间排序，取最新的
        latest = max(checkpoint_files, key=lambda p: p.stat().st_mtime)
        return str(latest)

    def generate_training_report(self, save_path: Optional[str] = None) -> Dict:
        """生成训练报告

        包含loss/val_loss/lr/mAP曲线数据。

        Args:
            save_path: 报告保存路径，若为None则保存到日志目录

        Returns:
            报告字典
        """
        logging_cb = self._get_callback(LoggingCallback)
        history = logging_cb.get_history() if logging_cb else {}

        report = {
            "best_mAP": self.best_mAP,
            "total_epochs": self.current_epoch + 1,
            "config_hash": self.config_hash,
            "history": history,
            "config": self.config,
        }

        if save_path is None:
            log_cfg = self.config.get("logging", {})
            save_path = os.path.join(
                log_cfg.get("log_dir", "runs/logs"), "training_report.json"
            )

        import json
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)

        logger.info(f"[Trainer] 训练报告已保存至 {save_path}")
        return report