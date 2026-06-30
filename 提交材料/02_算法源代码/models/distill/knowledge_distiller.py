"""
知识蒸馏模块

实现教师-学生模型的知识蒸馏训练，包含：
- 特征蒸馏：L_feat = MSE(F_teacher, F_student)，对齐BiFPN输出特征
- 响应蒸馏：L_resp = KL(σ(z_t/T), σ(z_s/T))，T=4，类别+目标性
- 蒸馏损失：L_distill = L_det^student + α·L_feat + β·L_resp（α=0.5, β=1.0）
- 教师模型不可用时跳过蒸馏，直接独立训练

原理：
    知识蒸馏通过让小模型（学生）学习大模型（教师）的中间表示和输出分布，
    在保持较小模型体积的同时获得接近大模型的精度。

    特征蒸馏：对齐教师和学生BiFPN输出的多尺度特征图，
    使学生模型学习到教师的特征表示能力。

    响应蒸馏：对齐教师和学生的分类与目标性预测分布，
    使用KL散度衡量 softened 输出的差异。
    温度T越高，分布越soft，包含更多类间关系信息。

Example:
    >>> distiller = KnowledgeDistiller(
    ...     teacher_model=teacher,
    ...     student_model=student,
    ...     alpha=0.5, beta=1.0, temperature=4.0,
    ... )
    >>> distiller.train(train_loader, val_loader, optimizer, epochs=100)
"""

import copy
import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class FeatureDistillationLoss(nn.Module):
    """特征蒸馏损失

    使用MSE损失对齐教师和学生BiFPN输出的多尺度特征图。

    对于每个尺度（P3/P4/P5），计算：
        L_feat_i = MSE(F_teacher_i, F_student_i)

    总特征蒸馏损失为三个尺度的平均：
        L_feat = (L_feat_P3 + L_feat_P4 + L_feat_P5) / 3

    当教师和学生特征通道数不同时，使用1x1卷积对齐。

    Args:
        teacher_channels: 教师BiFPN输出通道数，默认256
        student_channels: 学生BiFPN输出通道数，默认256
        num_scales: 特征尺度数，默认3（P3/P4/P5）

    Example:
        >>> loss_fn = FeatureDistillationLoss(teacher_channels=256, student_channels=256)
        >>> loss = loss_fn(teacher_features, student_features)
    """

    def __init__(
        self,
        teacher_channels: int = 256,
        student_channels: int = 256,
        num_scales: int = 3,
    ):
        super().__init__()
        self.num_scales = num_scales

        # 通道对齐层（当教师和学生通道数不同时使用）
        self.align_layers = nn.ModuleList()
        for _ in range(num_scales):
            if teacher_channels != student_channels:
                self.align_layers.append(
                    nn.Conv2d(student_channels, teacher_channels, kernel_size=1, bias=False)
                )
            else:
                self.align_layers.append(nn.Identity())

    def forward(
        self,
        teacher_features: List[torch.Tensor],
        student_features: List[torch.Tensor],
    ) -> torch.Tensor:
        """计算特征蒸馏损失

        Args:
            teacher_features: 教师特征图列表 [P3, P4, P5]
                每个形状 (B, C_t, H_i, W_i)
            student_features: 学生特征图列表 [P3, P4, P5]
                每个形状 (B, C_s, H_i, W_i)

        Returns:
            特征蒸馏损失标量
        """
        total_loss = torch.tensor(0.0, device=teacher_features[0].device)

        for i in range(min(len(teacher_features), len(student_features), self.num_scales)):
            t_feat = teacher_features[i]
            s_feat = student_features[i]

            # 对齐学生通道到教师通道
            s_feat_aligned = self.align_layers[i](s_feat)

            # 确保空间尺寸一致
            if s_feat_aligned.shape[2:] != t_feat.shape[2:]:
                s_feat_aligned = F.interpolate(
                    s_feat_aligned,
                    size=t_feat.shape[2:],
                    mode="bilinear",
                    align_corners=False,
                )

            # MSE损失
            total_loss = total_loss + F.mse_loss(s_feat_aligned, t_feat)

        return total_loss / min(len(teacher_features), len(student_features), self.num_scales)


class ResponseDistillationLoss(nn.Module):
    """响应蒸馏损失

    使用KL散度对齐教师和学生的分类与目标性预测分布。

    对于分类和目标性预测：
        L_resp = KL(σ(z_t/T), σ(z_s/T))

    其中σ为sigmoid函数，T为温度参数。
    温度T越高，分布越soft，包含更多类间关系信息。

    Args:
        temperature: 蒸馏温度，默认4.0
        num_classes: 检测类别数，默认3

    Example:
        >>> loss_fn = ResponseDistillationLoss(temperature=4.0, num_classes=3)
        >>> loss = loss_fn(teacher_outputs, student_outputs)
    """

    def __init__(
        self,
        temperature: float = 4.0,
        num_classes: int = 3,
    ):
        super().__init__()
        self.temperature = temperature
        self.num_classes = num_classes

    def forward(
        self,
        teacher_outputs: Dict[str, List[torch.Tensor]],
        student_outputs: Dict[str, List[torch.Tensor]],
    ) -> torch.Tensor:
        """计算响应蒸馏损失

        Args:
            teacher_outputs: 教师模型输出，包含 'cls' 和 'obj' 键
                - cls: 分类预测列表，每个 (B, num_classes, H, W)
                - obj: 目标性预测列表，每个 (B, 1, H, W)
            student_outputs: 学生模型输出，同上

        Returns:
            响应蒸馏损失标量
        """
        T = self.temperature
        total_loss = torch.tensor(0.0)
        num_components = 0

        # 分类蒸馏
        teacher_cls = teacher_outputs.get("cls", [])
        student_cls = student_outputs.get("cls", [])

        for t_cls, s_cls in zip(teacher_cls, student_cls):
            if t_cls.shape != s_cls.shape:
                # 空间尺寸对齐
                s_cls = F.interpolate(
                    s_cls, size=t_cls.shape[2:], mode="bilinear", align_corners=False
                )

            # Softened sigmoid
            t_soft = torch.sigmoid(t_cls / T)
            s_soft = torch.sigmoid(s_cls / T)

            # KL散度（使用二元交叉熵近似）
            cls_loss = F.binary_cross_entropy(s_soft, t_soft.detach(), reduction="mean")
            total_loss = total_loss + cls_loss * (T * T)  # 温度缩放
            num_components += 1

        # 目标性蒸馏
        teacher_obj = teacher_outputs.get("obj", [])
        student_obj = student_outputs.get("obj", [])

        for t_obj, s_obj in zip(teacher_obj, student_obj):
            if t_obj.shape != s_obj.shape:
                s_obj = F.interpolate(
                    s_obj, size=t_obj.shape[2:], mode="bilinear", align_corners=False
                )

            t_soft = torch.sigmoid(t_obj / T)
            s_soft = torch.sigmoid(s_obj / T)

            obj_loss = F.binary_cross_entropy(s_soft, t_soft.detach(), reduction="mean")
            total_loss = total_loss + obj_loss * (T * T)
            num_components += 1

        if num_components > 0:
            total_loss = total_loss / num_components

        return total_loss


class KnowledgeDistiller:
    """知识蒸馏训练器

    实现教师-学生模型的知识蒸馏训练：
    - 特征蒸馏：对齐BiFPN输出特征
    - 响应蒸馏：对齐分类和目标性预测分布
    - 蒸馏损失：L_distill = L_det^student + α·L_feat + β·L_resp

    教师模型不可用时跳过蒸馏，直接独立训练。

    Args:
        teacher_model: 教师模型（大模型），若为None则跳过蒸馏
        student_model: 学生模型（小模型）
        alpha: 特征蒸馏损失权重，默认0.5
        beta: 响应蒸馏损失权重，默认1.0
        temperature: 蒸馏温度，默认4.0
        teacher_channels: 教师BiFPN输出通道数，默认256
        student_channels: 学生BiFPN输出通道数，默认256
        num_classes: 检测类别数，默认3

    Example:
        >>> distiller = KnowledgeDistiller(
        ...     teacher_model=teacher,
        ...     student_model=student,
        ...     alpha=0.5, beta=1.0, temperature=4.0,
        ... )
        >>> result = distiller.train(
        ...     train_loader=train_loader,
        ...     val_loader=val_loader,
        ...     optimizer=optimizer,
        ...     epochs=100,
        ... )
    """

    def __init__(
        self,
        teacher_model: Optional[nn.Module],
        student_model: nn.Module,
        alpha: float = 0.5,
        beta: float = 1.0,
        temperature: float = 4.0,
        teacher_channels: int = 256,
        student_channels: int = 256,
        num_classes: int = 3,
    ):
        self.teacher_model = teacher_model
        self.student_model = student_model
        self.alpha = alpha
        self.beta = beta
        self.temperature = temperature
        self.num_classes = num_classes

        # 教师模型不可用时跳过蒸馏
        self.distillation_enabled = teacher_model is not None

        if self.distillation_enabled:
            # 冻结教师模型
            self.teacher_model.eval()
            for param in self.teacher_model.parameters():
                param.requires_grad = False

            # 初始化蒸馏损失函数
            self.feat_loss_fn = FeatureDistillationLoss(
                teacher_channels=teacher_channels,
                student_channels=student_channels,
            )
            self.resp_loss_fn = ResponseDistillationLoss(
                temperature=temperature,
                num_classes=num_classes,
            )

            logger.info(
                f"[KnowledgeDistiller] 蒸馏模式启用: "
                f"α={alpha}, β={beta}, T={temperature}"
            )
        else:
            logger.info(
                "[KnowledgeDistiller] 教师模型不可用，跳过蒸馏，"
                "将直接独立训练学生模型"
            )

    def compute_distillation_loss(
        self,
        images: torch.Tensor,
        targets: List[Dict],
        student_outputs: Optional[Dict] = None,
    ) -> Dict[str, torch.Tensor]:
        """计算蒸馏损失

        L_distill = L_det^student + α·L_feat + β·L_resp

        Args:
            images: 输入图像 (B, 3, H, W)
            targets: 目标标注列表
            student_outputs: 学生模型输出（若为None则重新前向传播）

        Returns:
            损失字典，包含：
            - total_loss: 总蒸馏损失
            - det_loss: 学生检测损失
            - feat_loss: 特征蒸馏损失
            - resp_loss: 响应蒸馏损失
        """
        # 学生前向传播
        if student_outputs is None:
            student_outputs = self.student_model(images, targets=targets)

        det_loss = student_outputs.get("loss", student_outputs.get("total_loss", torch.tensor(0.0)))

        if not self.distillation_enabled:
            return {
                "total_loss": det_loss,
                "det_loss": det_loss,
                "feat_loss": torch.tensor(0.0, device=images.device),
                "resp_loss": torch.tensor(0.0, device=images.device),
            }

        # 教师前向传播（不计算梯度）
        with torch.no_grad():
            teacher_outputs = self.teacher_model(images)

        # 提取BiFPN特征用于特征蒸馏
        teacher_features = self._extract_bifpn_features(self.teacher_model, images)
        student_features = self._extract_bifpn_features(self.student_model, images)

        # 计算特征蒸馏损失
        if teacher_features and student_features:
            feat_loss = self.feat_loss_fn(teacher_features, student_features)
        else:
            feat_loss = torch.tensor(0.0, device=images.device)

        # 计算响应蒸馏损失
        resp_loss = self.resp_loss_fn(teacher_outputs, student_outputs)

        # 总蒸馏损失
        total_loss = det_loss + self.alpha * feat_loss + self.beta * resp_loss

        return {
            "total_loss": total_loss,
            "det_loss": det_loss,
            "feat_loss": feat_loss,
            "resp_loss": resp_loss,
        }

    def _extract_bifpn_features(
        self, model: nn.Module, images: torch.Tensor
    ) -> List[torch.Tensor]:
        """提取BiFPN输出特征

        通过hook或直接调用提取模型BiFPN层的输出特征图。

        Args:
            model: 模型
            images: 输入图像

        Returns:
            特征图列表 [P3, P4, P5]
        """
        features = []

        # 尝试通过模型结构直接提取
        # YOLOv11WaterRescue的结构: backbone -> bifpn -> cbam -> head
        try:
            with torch.no_grad() if not model.training else torch.enable_grad():
                # Backbone
                p3, p4, p5 = model.backbone(images)
                # BiFPN
                p3, p4, p5 = model.bifpn(p3, p4, p5)
                features = [p3, p4, p5]
        except (AttributeError, RuntimeError) as e:
            logger.debug(f"[KnowledgeDistiller] 无法直接提取BiFPN特征: {e}")
            # 使用hook方式提取
            features = self._extract_features_with_hook(model, images)

        return features

    def _extract_features_with_hook(
        self, model: nn.Module, images: torch.Tensor
    ) -> List[torch.Tensor]:
        """使用hook提取中间特征

        当无法直接调用模型子模块时，使用forward hook提取特征。

        Args:
            model: 模型
            images: 输入图像

        Returns:
            特征图列表
        """
        features = []
        hooks = []

        def hook_fn(module, input, output):
            if isinstance(output, (tuple, list)):
                for o in output:
                    if isinstance(o, torch.Tensor) and o.dim() == 4:
                        features.append(o)
            elif isinstance(output, torch.Tensor) and output.dim() == 4:
                features.append(output)

        # 注册hook到BiFPN层
        for name, module in model.named_modules():
            if hasattr(module, 'get_out_channels') or 'bifpn' in name.lower():
                h = module.register_forward_hook(hook_fn)
                hooks.append(h)
                if len(hooks) >= 3:
                    break

        # 前向传播
        try:
            with torch.no_grad() if not model.training else torch.enable_grad():
                if model.training:
                    model(images)
                else:
                    model(images)
        except Exception:
            pass
        finally:
            # 移除hook
            for h in hooks:
                h.remove()

        return features

    def train(
        self,
        train_loader: Any,
        val_loader: Any,
        optimizer: torch.optim.Optimizer,
        epochs: int = 100,
        device: torch.device = None,
        scheduler: Optional[Any] = None,
        gradient_clip: float = 10.0,
        print_freq: int = 50,
    ) -> Dict[str, Any]:
        """执行知识蒸馏训练

        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            optimizer: 优化器
            epochs: 训练轮数
            device: 计算设备
            scheduler: 学习率调度器
            gradient_clip: 梯度裁剪阈值
            print_freq: 打印频率

        Returns:
            训练结果字典
        """
        if device is None:
            device = next(self.student_model.parameters()).device

        self.student_model.train()
        if self.distillation_enabled:
            self.teacher_model.eval()

        history = {
            "train_loss": [],
            "det_loss": [],
            "feat_loss": [],
            "resp_loss": [],
            "val_loss": [],
        }

        logger.info(
            f"[KnowledgeDistiller] 开始训练, epochs={epochs}, "
            f"distillation={'enabled' if self.distillation_enabled else 'disabled'}"
        )

        for epoch in range(epochs):
            epoch_losses = {"total": 0.0, "det": 0.0, "feat": 0.0, "resp": 0.0}
            num_batches = 0

            for batch_idx, batch_data in enumerate(train_loader):
                # 解包数据
                if len(batch_data) == 3:
                    images, annotations, meta_list = batch_data
                else:
                    images, annotations, meta_list = batch_data[0], batch_data[1], batch_data[-1]

                images = images.to(device, non_blocking=True)
                targets = self._build_targets(annotations, device)

                # 计算蒸馏损失
                losses = self.compute_distillation_loss(images, targets)
                total_loss = losses["total_loss"]

                # 反向传播
                optimizer.zero_grad()
                total_loss.backward()

                if gradient_clip > 0:
                    nn.utils.clip_grad_norm_(
                        self.student_model.parameters(), gradient_clip
                    )

                optimizer.step()

                # 累计损失
                epoch_losses["total"] += total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss
                epoch_losses["det"] += losses["det_loss"].item() if isinstance(losses["det_loss"], torch.Tensor) else losses["det_loss"]
                epoch_losses["feat"] += losses["feat_loss"].item() if isinstance(losses["feat_loss"], torch.Tensor) else losses["feat_loss"]
                epoch_losses["resp"] += losses["resp_loss"].item() if isinstance(losses["resp_loss"], torch.Tensor) else losses["resp_loss"]
                num_batches += 1

                if (batch_idx + 1) % print_freq == 0:
                    logger.info(
                        f"[KnowledgeDistiller] Epoch [{epoch + 1}] "
                        f"Batch [{batch_idx + 1}] "
                        f"Loss: {total_loss.item():.4f}"
                    )

            # 记录epoch平均损失
            for key in epoch_losses:
                epoch_losses[key] /= max(num_batches, 1)

            history["train_loss"].append(epoch_losses["total"])
            history["det_loss"].append(epoch_losses["det"])
            history["feat_loss"].append(epoch_losses["feat"])
            history["resp_loss"].append(epoch_losses["resp"])

            # 验证
            val_loss = self._evaluate(val_loader, device)
            history["val_loss"].append(val_loss)

            if scheduler is not None:
                scheduler.step()

            if (epoch + 1) % 10 == 0:
                logger.info(
                    f"[KnowledgeDistiller] Epoch [{epoch + 1}/{epochs}] "
                    f"Train: {epoch_losses['total']:.4f} "
                    f"(det={epoch_losses['det']:.4f}, "
                    f"feat={epoch_losses['feat']:.4f}, "
                    f"resp={epoch_losses['resp']:.4f}) "
                    f"Val: {val_loss:.4f}"
                )

        logger.info("[KnowledgeDistiller] 训练完成")
        return {
            "student_model": self.student_model,
            "history": history,
            "distillation_enabled": self.distillation_enabled,
        }

    def _evaluate(self, val_loader: Any, device: torch.device) -> float:
        """评估学生模型验证损失

        Args:
            val_loader: 验证数据加载器
            device: 计算设备

        Returns:
            平均验证损失
        """
        self.student_model.eval()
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

                losses = self.compute_distillation_loss(images, targets)
                loss = losses["total_loss"]

                total_loss += loss.item() if isinstance(loss, torch.Tensor) else loss
                num_batches += 1

        self.student_model.train()
        return total_loss / max(num_batches, 1)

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