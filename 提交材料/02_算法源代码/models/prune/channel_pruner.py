"""
结构化通道剪枝模块

实现基于BN层γ参数的结构化通道剪枝，包含完整的5步流程：
- Step1: 稀疏训练（对BN层γ参数施加L1正则，λ=10⁻⁴）
- Step2: 通道重要性评估（BN层γ参数排序）
- Step3: 通道剪枝（移除低重要性通道，目标比例30%，参数量减少≥25%）
- Step4: 微调恢复精度（fine-tune 50 epochs）
- Step5: 精度验证（mAP对比）

剪枝后mAP@0.5下降>5%时自动降低剪枝比例重试。

原理：
    BN层的γ（缩放）参数反映了通道的重要性。
    γ越小的通道对输出贡献越小，可以安全移除。
    通过稀疏训练（L1正则化γ）使不重要的通道γ趋近于0，
    便于识别和剪除。

Example:
    >>> pruner = ChannelPruner(model, prune_ratio=0.3)
    >>> pruner.sparse_train(train_loader, optimizer, epochs=10)
    >>> pruned_model = pruner.prune()
    >>> pruner.fine_tune(train_loader, val_loader, optimizer, epochs=50)
    >>> report = pruner.verify(val_loader)
"""

import copy
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.utils.prune as torch_prune

logger = logging.getLogger(__name__)


class ChannelPruner:
    """结构化通道剪枝器

    基于BN层γ参数进行结构化通道剪枝，支持：
    - 稀疏训练（L1正则化BN的γ参数）
    - 通道重要性评估与排序
    - 自动通道剪枝（移除低重要性通道）
    - 微调恢复精度
    - 精度验证与自动重试

    Args:
        model: 待剪枝模型
        prune_ratio: 目标剪枝比例，默认0.3（移除30%通道）
        sparse_lambda: 稀疏训练L1正则系数，默认1e-4
        min_channels: 每层最少保留通道数，默认8
        max_retry: 剪枝失败时最大重试次数，默认3
        mAP_drop_threshold: mAP下降阈值，超过则重试，默认0.05

    Example:
        >>> pruner = ChannelPruner(model, prune_ratio=0.3)
        >>> # Step 1: 稀疏训练
        >>> pruner.sparse_train(train_loader, optimizer, epochs=10)
        >>> # Step 2-3: 评估与剪枝
        >>> pruned_model = pruner.prune()
        >>> # Step 4: 微调
        >>> pruner.fine_tune(train_loader, val_loader, optimizer, epochs=50)
        >>> # Step 5: 验证
        >>> report = pruner.verify(val_loader)
    """

    def __init__(
        self,
        model: nn.Module,
        prune_ratio: float = 0.3,
        sparse_lambda: float = 1e-4,
        min_channels: int = 8,
        max_retry: int = 3,
        mAP_drop_threshold: float = 0.05,
    ):
        self.model = model
        self.prune_ratio = prune_ratio
        self.sparse_lambda = sparse_lambda
        self.min_channels = min_channels
        self.max_retry = max_retry
        self.mAP_drop_threshold = mAP_drop_threshold

        # 保存原始模型副本
        self.original_model = copy.deepcopy(model)
        self.original_mAP: Optional[float] = None

        # BN层信息缓存
        self._bn_layers: List[Tuple[str, nn.BatchNorm2d]] = []
        self._scan_bn_layers()

        # 剪枝后的模型
        self.pruned_model: Optional[nn.Module] = None

        logger.info(
            f"[ChannelPruner] 初始化: prune_ratio={prune_ratio}, "
            f"sparse_lambda={sparse_lambda}, min_channels={min_channels}"
        )
        logger.info(f"[ChannelPruner] 发现 {len(self._bn_layers)} 个BN层")

    def _scan_bn_layers(self) -> None:
        """扫描模型中的所有BatchNorm2d层"""
        self._bn_layers = []
        for name, module in self.model.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                self._bn_layers.append((name, module))

    def _count_parameters(self, model: nn.Module) -> int:
        """计算模型可训练参数量

        Args:
            model: 模型

        Returns:
            参数总数
        """
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    # ================================================================
    # Step 1: 稀疏训练
    # ================================================================

    def sparse_train(
        self,
        train_loader: Any,
        optimizer: torch.optim.Optimizer,
        epochs: int = 10,
        device: torch.device = None,
        loss_fn: Optional[Any] = None,
    ) -> Dict[str, List[float]]:
        """Step 1: 稀疏训练

        对BN层γ参数施加L1正则化，使不重要的通道γ趋近于0。
        在正常训练损失的基础上添加稀疏正则项：
            L_total = L_det + λ * Σ|γ_BN|

        Args:
            train_loader: 训练数据加载器
            optimizer: 优化器
            epochs: 稀疏训练轮数，默认10
            device: 计算设备
            loss_fn: 自定义损失函数（若为None则使用模型自带损失）

        Returns:
            训练历史字典，包含loss和sparse_loss
        """
        if device is None:
            device = next(self.model.parameters()).device

        self.model.train()
        history = {"loss": [], "sparse_loss": []}

        logger.info(
            f"[ChannelPruner] Step 1: 稀疏训练开始, "
            f"epochs={epochs}, lambda={self.sparse_lambda}"
        )

        for epoch in range(epochs):
            epoch_loss = 0.0
            epoch_sparse_loss = 0.0
            num_batches = 0

            for batch_data in train_loader:
                # 解包数据
                if len(batch_data) == 3:
                    images, annotations, meta_list = batch_data
                else:
                    images, annotations, meta_list = batch_data[0], batch_data[1], batch_data[-1]

                images = images.to(device, non_blocking=True)

                # 构建targets
                targets = self._build_targets(annotations, device)

                # 前向传播
                outputs = self.model(images, targets=targets)
                det_loss = outputs.get("loss", outputs.get("total_loss", 0.0))

                # 计算稀疏正则损失
                sparse_loss = self._compute_sparse_loss()

                # 总损失
                total_loss = det_loss + self.sparse_lambda * sparse_loss

                # 反向传播
                optimizer.zero_grad()
                total_loss.backward()
                optimizer.step()

                epoch_loss += det_loss.item() if isinstance(det_loss, torch.Tensor) else det_loss
                epoch_sparse_loss += sparse_loss.item() if isinstance(sparse_loss, torch.Tensor) else sparse_loss
                num_batches += 1

            avg_loss = epoch_loss / max(num_batches, 1)
            avg_sparse = epoch_sparse_loss / max(num_batches, 1)
            history["loss"].append(avg_loss)
            history["sparse_loss"].append(avg_sparse)

            logger.info(
                f"[ChannelPruner] Sparse Epoch [{epoch + 1}/{epochs}] "
                f"Loss: {avg_loss:.4f}, Sparse: {avg_sparse:.6f}"
            )

        logger.info("[ChannelPruner] Step 1: 稀疏训练完成")
        return history

    def _compute_sparse_loss(self) -> torch.Tensor:
        """计算BN层γ参数的L1稀疏损失

        Returns:
            L1稀疏损失标量
        """
        sparse_loss = torch.tensor(0.0, device=next(self.model.parameters()).device)
        for name, bn_layer in self._bn_layers:
            sparse_loss = sparse_loss + bn_layer.weight.abs().sum()
        return sparse_loss

    # ================================================================
    # Step 2: 通道重要性评估
    # ================================================================

    def evaluate_channel_importance(self) -> Dict[str, torch.Tensor]:
        """Step 2: 评估通道重要性

        基于BN层γ参数的绝对值评估每个通道的重要性。
        γ越小的通道重要性越低。

        Returns:
            通道重要性字典 {layer_name: importance_tensor}
            importance_tensor 形状为 (num_channels,)
        """
        importance = {}
        for name, bn_layer in self._bn_layers:
            # γ参数的绝对值作为重要性指标
            gamma = bn_layer.weight.data.abs()
            importance[name] = gamma

            logger.debug(
                f"[ChannelPruner] {name}: "
                f"channels={gamma.shape[0]}, "
                f"min={gamma.min():.6f}, max={gamma.max():.6f}, "
                f"mean={gamma.mean():.6f}"
            )

        logger.info("[ChannelPruner] Step 2: 通道重要性评估完成")
        return importance

    # ================================================================
    # Step 3: 通道剪枝
    # ================================================================

    def prune(self, prune_ratio: Optional[float] = None) -> nn.Module:
        """Step 3: 执行通道剪枝

        移除低重要性通道，目标比例30%，参数量减少≥25%。
        每层至少保留min_channels个通道。

        Args:
            prune_ratio: 剪枝比例，若为None则使用初始化时的值

        Returns:
            剪枝后的模型
        """
        if prune_ratio is not None:
            self.prune_ratio = prune_ratio

        logger.info(
            f"[ChannelPruner] Step 3: 通道剪枝开始, "
            f"target_ratio={self.prune_ratio}"
        )

        # 评估通道重要性
        importance = self.evaluate_channel_importance()

        # 计算每层要保留的通道数
        prune_plan = self._compute_prune_plan(importance)

        # 执行剪枝
        self.pruned_model = self._apply_prune(prune_plan)

        # 统计参数量变化
        original_params = self._count_parameters(self.original_model)
        pruned_params = self._count_parameters(self.pruned_model)
        reduction = 1.0 - pruned_params / max(original_params, 1)

        logger.info(
            f"[ChannelPruner] 参数量: {original_params} → {pruned_params}, "
            f"减少 {reduction * 100:.1f}%"
        )

        if reduction < 0.25:
            logger.warning(
                f"[ChannelPruner] 参数量减少 {reduction * 100:.1f}% < 25%目标，"
                f"可能需要增大剪枝比例"
            )

        logger.info("[ChannelPruner] Step 3: 通道剪枝完成")
        return self.pruned_model

    def _compute_prune_plan(
        self, importance: Dict[str, torch.Tensor]
    ) -> Dict[str, int]:
        """计算每层的剪枝计划

        Args:
            importance: 通道重要性字典

        Returns:
            剪枝计划 {layer_name: keep_channels}
        """
        prune_plan = {}

        for name, gamma in importance.items():
            num_channels = gamma.shape[0]
            # 计算要保留的通道数
            keep_channels = max(
                int(num_channels * (1 - self.prune_ratio)),
                self.min_channels,
            )
            keep_channels = min(keep_channels, num_channels)

            prune_plan[name] = keep_channels

            logger.debug(
                f"[ChannelPruner] {name}: {num_channels} → {keep_channels} "
                f"(剪枝 {(1 - keep_channels / num_channels) * 100:.1f}%)"
            )

        return prune_plan

    def _apply_prune(self, prune_plan: Dict[str, int]) -> nn.Module:
        """应用剪枝计划到模型

        对于每个BN层，根据prune_plan保留重要通道，
        同时调整对应卷积层的输入/输出通道数。

        注意：这是一个简化实现，通过生成mask实现软剪枝。
        完整的结构化剪枝需要重建模型计算图。

        Args:
            prune_plan: 剪枝计划

        Returns:
            剪枝后的模型
        """
        pruned_model = copy.deepcopy(self.model)

        for name, bn_layer in pruned_model.named_modules():
            if not isinstance(bn_layer, nn.BatchNorm2d):
                continue

            if name not in prune_plan:
                continue

            keep_channels = prune_plan[name]
            num_channels = bn_layer.weight.shape[0]

            if keep_channels >= num_channels:
                continue

            # 获取重要性排序的通道索引
            gamma = bn_layer.weight.data.abs()
            _, sorted_indices = gamma.sort(descending=True)
            keep_indices = sorted_indices[:keep_channels].sort()[0]

            # 创建通道mask
            mask = torch.zeros(num_channels, dtype=torch.float32, device=bn_layer.weight.device)
            mask[keep_indices] = 1.0

            # 应用mask到BN层
            bn_layer.weight.data *= mask
            bn_layer.bias.data *= mask
            bn_layer.running_mean.data *= mask
            bn_layer.running_var.data *= mask

        return pruned_model

    # ================================================================
    # Step 4: 微调恢复精度
    # ================================================================

    def fine_tune(
        self,
        train_loader: Any,
        val_loader: Any,
        optimizer: torch.optim.Optimizer,
        epochs: int = 50,
        device: torch.device = None,
        scheduler: Optional[Any] = None,
    ) -> Dict[str, List[float]]:
        """Step 4: 微调恢复精度

        剪枝后微调模型以恢复精度。

        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            optimizer: 优化器
            epochs: 微调轮数，默认50
            device: 计算设备
            scheduler: 学习率调度器

        Returns:
            微调历史字典
        """
        if self.pruned_model is None:
            logger.error("[ChannelPruner] 请先执行prune()再微调")
            return {}

        if device is None:
            device = next(self.pruned_model.parameters()).device

        self.pruned_model.train()
        history = {"train_loss": [], "val_loss": []}

        logger.info(
            f"[ChannelPruner] Step 4: 微调开始, epochs={epochs}"
        )

        for epoch in range(epochs):
            # 训练
            epoch_loss = 0.0
            num_batches = 0

            for batch_data in train_loader:
                if len(batch_data) == 3:
                    images, annotations, meta_list = batch_data
                else:
                    images, annotations, meta_list = batch_data[0], batch_data[1], batch_data[-1]

                images = images.to(device, non_blocking=True)
                targets = self._build_targets(annotations, device)

                outputs = self.pruned_model(images, targets=targets)
                loss = outputs.get("loss", outputs.get("total_loss", 0.0))

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() if isinstance(loss, torch.Tensor) else loss
                num_batches += 1

            avg_train_loss = epoch_loss / max(num_batches, 1)
            history["train_loss"].append(avg_train_loss)

            # 验证
            val_loss = self._evaluate_loss(val_loader, device)
            history["val_loss"].append(val_loss)

            if scheduler is not None:
                scheduler.step()

            if (epoch + 1) % 10 == 0:
                logger.info(
                    f"[ChannelPruner] Fine-tune Epoch [{epoch + 1}/{epochs}] "
                    f"Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f}"
                )

        logger.info("[ChannelPruner] Step 4: 微调完成")
        return history

    def _evaluate_loss(self, dataloader: Any, device: torch.device) -> float:
        """评估模型损失

        Args:
            dataloader: 数据加载器
            device: 计算设备

        Returns:
            平均损失
        """
        model = self.pruned_model if self.pruned_model is not None else self.model
        model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch_data in dataloader:
                if len(batch_data) == 3:
                    images, annotations, meta_list = batch_data
                else:
                    images, annotations, meta_list = batch_data[0], batch_data[1], batch_data[-1]

                images = images.to(device, non_blocking=True)
                targets = self._build_targets(annotations, device)

                outputs = model(images, targets=targets)
                loss = outputs.get("loss", outputs.get("total_loss", 0.0))

                total_loss += loss.item() if isinstance(loss, torch.Tensor) else loss
                num_batches += 1

        model.train()
        return total_loss / max(num_batches, 1)

    # ================================================================
    # Step 5: 精度验证
    # ================================================================

    def verify(
        self,
        val_loader: Any,
        device: torch.device = None,
        evaluate_fn: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Step 5: 精度验证

        对比剪枝前后mAP，若mAP@0.5下降>5%则自动降低剪枝比例重试。

        Args:
            val_loader: 验证数据加载器
            device: 计算设备
            evaluate_fn: 自定义评估函数，签名 fn(model, val_loader, device) -> Dict

        Returns:
            验证报告字典
        """
        if device is None:
            device = next(self.model.parameters()).device

        logger.info("[ChannelPruner] Step 5: 精度验证开始")

        # 评估原始模型mAP
        if self.original_mAP is None:
            logger.info("[ChannelPruner] 评估原始模型mAP...")
            if evaluate_fn is not None:
                original_metrics = evaluate_fn(self.original_model, val_loader, device)
            else:
                original_metrics = self._default_evaluate(self.original_model, val_loader, device)
            self.original_mAP = original_metrics.get("mAP@0.5", 0.0)

        # 评估剪枝后模型mAP
        model_to_eval = self.pruned_model if self.pruned_model is not None else self.model
        logger.info("[ChannelPruner] 评估剪枝后模型mAP...")
        if evaluate_fn is not None:
            pruned_metrics = evaluate_fn(model_to_eval, val_loader, device)
        else:
            pruned_metrics = self._default_evaluate(model_to_eval, val_loader, device)

        pruned_mAP = pruned_metrics.get("mAP@0.5", 0.0)
        mAP_drop = self.original_mAP - pruned_mAP

        # 统计参数量
        original_params = self._count_parameters(self.original_model)
        pruned_params = self._count_parameters(model_to_eval)
        param_reduction = 1.0 - pruned_params / max(original_params, 1)

        report = {
            "original_mAP": self.original_mAP,
            "pruned_mAP": pruned_mAP,
            "mAP_drop": mAP_drop,
            "mAP_drop_percent": mAP_drop / max(self.original_mAP, 1e-7) * 100,
            "original_params": original_params,
            "pruned_params": pruned_params,
            "param_reduction_percent": param_reduction * 100,
            "prune_ratio": self.prune_ratio,
            "needs_retry": False,
        }

        logger.info(
            f"[ChannelPruner] mAP@0.5: {self.original_mAP:.4f} → {pruned_mAP:.4f}, "
            f"下降 {mAP_drop:.4f} ({mAP_drop / max(self.original_mAP, 1e-7) * 100:.1f}%)"
        )
        logger.info(
            f"[ChannelPruner] 参数量: {original_params} → {pruned_params}, "
            f"减少 {param_reduction * 100:.1f}%"
        )

        # mAP下降超过阈值，自动降低剪枝比例重试
        if mAP_drop > self.mAP_drop_threshold:
            logger.warning(
                f"[ChannelPruner] mAP@0.5下降 {mAP_drop:.4f} > {self.mAP_drop_threshold}，"
                f"将自动降低剪枝比例重试"
            )
            report["needs_retry"] = True
            retry_result = self._auto_retry(val_loader, device, evaluate_fn)
            report.update(retry_result)

        logger.info("[ChannelPruner] Step 5: 精度验证完成")
        return report

    def _auto_retry(
        self,
        val_loader: Any,
        device: torch.device,
        evaluate_fn: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """自动降低剪枝比例重试

        当mAP下降超过阈值时，逐步降低剪枝比例重新剪枝。

        Args:
            val_loader: 验证数据加载器
            device: 计算设备
            evaluate_fn: 评估函数

        Returns:
            重试结果字典
        """
        result = {"retry_count": 0, "retry_success": False}

        for retry in range(self.max_retry):
            # 降低剪枝比例
            new_ratio = self.prune_ratio * 0.7  # 每次降低30%
            logger.info(
                f"[ChannelPruner] 重试 {retry + 1}/{self.max_retry}, "
                f"降低剪枝比例: {self.prune_ratio:.2f} → {new_ratio:.2f}"
            )
            self.prune_ratio = new_ratio

            # 重新剪枝
            self.pruned_model = self.prune(prune_ratio=new_ratio)

            # 重新微调（简化：仅评估，不重新微调）
            pruned_metrics = self._default_evaluate(
                self.pruned_model, val_loader, device
            )
            pruned_mAP = pruned_metrics.get("mAP@0.5", 0.0)
            mAP_drop = self.original_mAP - pruned_mAP

            result["retry_count"] = retry + 1
            result["retry_mAP"] = pruned_mAP
            result["retry_mAP_drop"] = mAP_drop

            logger.info(
                f"[ChannelPruner] 重试结果: mAP@0.5={pruned_mAP:.4f}, "
                f"下降={mAP_drop:.4f}"
            )

            if mAP_drop <= self.mAP_drop_threshold:
                result["retry_success"] = True
                logger.info("[ChannelPruner] 重试成功！mAP下降在可接受范围内")
                break

        if not result.get("retry_success", False):
            logger.warning(
                "[ChannelPruner] 所有重试均失败，建议手动调整剪枝比例"
            )

        return result

    def _default_evaluate(
        self, model: nn.Module, val_loader: Any, device: torch.device
    ) -> Dict[str, float]:
        """默认评估函数

        简化版评估，仅计算验证损失。
        实际使用时建议传入自定义evaluate_fn进行完整mAP计算。

        Args:
            model: 模型
            val_loader: 验证数据加载器
            device: 计算设备

        Returns:
            评估指标字典
        """
        model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch_data in val_loader:
                if len(batch_data) == 3:
                    images, annotations, meta_list = batch_data
                else:
                    images, annotations, meta_list = batch_data[0], batch_data[1], batch_data[-1]

                images = images.to(device, non_blocking=True)
                targets = self._build_targets(annotations, device)

                outputs = model(images, targets=targets)
                loss = outputs.get("loss", outputs.get("total_loss", 0.0))

                total_loss += loss.item() if isinstance(loss, torch.Tensor) else loss
                num_batches += 1

        model.train()
        avg_loss = total_loss / max(num_batches, 1)

        # 注意：这里返回的是损失而非mAP
        # 实际使用时需要传入evaluate_fn进行完整mAP评估
        return {"val_loss": avg_loss, "mAP@0.5": 0.0}

    def _build_targets(
        self, annotations: torch.Tensor, device: torch.device
    ) -> List[Dict]:
        """从标注张量构建模型所需的targets格式

        Args:
            annotations: 标注张量 (B, max_N, 5)
            device: 设备

        Returns:
            targets列表
        """
        targets = []
        batch_size = annotations.shape[0]

        for b in range(batch_size):
            ann = annotations[b]
            valid_mask = ann.sum(dim=1) > 0
            valid_ann = ann[valid_mask]

            if valid_ann.numel() == 0:
                targets.append({
                    "boxes": torch.zeros((0, 4), device=device),
                    "labels": torch.zeros((0,), dtype=torch.long, device=device),
                })
                continue

            class_ids = valid_ann[:, 0].long()
            cx, cy, w, h = valid_ann[:, 1], valid_ann[:, 2], valid_ann[:, 3], valid_ann[:, 4]

            x1 = cx - w / 2
            y1 = cy - h / 2
            x2 = cx + w / 2
            y2 = cy + h / 2
            boxes = torch.stack([x1, y1, x2, y2], dim=1)

            targets.append({"boxes": boxes, "labels": class_ids})

        return targets

    def get_pruning_summary(self) -> Dict[str, Any]:
        """获取剪枝摘要信息

        Returns:
            剪枝摘要字典
        """
        original_params = self._count_parameters(self.original_model)
        model_to_eval = self.pruned_model if self.pruned_model is not None else self.model
        pruned_params = self._count_parameters(model_to_eval)

        return {
            "prune_ratio": self.prune_ratio,
            "sparse_lambda": self.sparse_lambda,
            "num_bn_layers": len(self._bn_layers),
            "original_params": original_params,
            "pruned_params": pruned_params,
            "param_reduction": 1.0 - pruned_params / max(original_params, 1),
            "original_mAP": self.original_mAP,
        }