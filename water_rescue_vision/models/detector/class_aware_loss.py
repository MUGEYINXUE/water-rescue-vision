"""
类别感知损失加权模块

针对水上救援数据集类别极度不平衡的问题（船只远多于落水者），
模型训练时容易偏向多数类，导致少数类（落水者）检测精度低。
本模块基于有效样本数的类别平衡策略，动态调整各类别的损失权重。

核心思想：
    1. Class Balanced Loss: 基于有效样本数计算类别权重
       - 有效样本数 = (1 - β^n) / (1 - β)，n为该类样本数
       - 类别权重 = 1 / 有效样本数^(1-γ)，γ为调节因子
    2. 动态权重调整: 根据每个epoch的类别检测难度自适应调整
       - 检测难度 = 1 - 类别AP（AP越低，权重越高）
       - 动态权重 = 静态权重 * (1 + α * 检测难度)
    3. Focal Loss + 类别权重联合优化
       - Focal Loss关注难样本，类别权重关注少数类
       - 两者联合使用，同时解决样本难度和类别不平衡问题

支持两种模式：
    - static: 静态权重（基于数据分布，训练中不变）
    - dynamic: 动态权重（基于训练状态，每个epoch更新）
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassAwareLoss(nn.Module):
    """类别感知损失加权模块

    基于有效样本数的类别平衡策略，解决水上救援数据集类别不平衡问题。
    支持静态权重（基于数据分布）和动态权重（基于训练状态）两种模式。

    Args:
        num_classes: 类别数量，默认5（person, boat, surfboard, wood, life_buoy）
        samples_per_class: 每个类别的样本数列表，长度为num_classes
                          例如 [200, 5000, 800, 300, 150] 表示各类别样本数
        beta: 有效样本数的指数衰减系数，默认0.9999
              β越接近1，权重越平滑；β越小，权重差异越大
        focal_gamma: Focal Loss的聚焦参数，默认2.0
                    γ=0时退化为标准交叉熵，γ越大越关注难样本
        mode: 权重模式，"static"（静态）或"dynamic"（动态），默认"dynamic"
        dynamic_alpha: 动态权重调节因子，默认0.5
                      控制检测难度对权重的影响程度

    Example:
        >>> # 静态模式：基于数据分布
        >>> loss_fn = ClassAwareLoss(
        ...     num_classes=5,
        ...     samples_per_class=[200, 5000, 800, 300, 150],
        ...     mode="static",
        ... )
        >>> cls_pred = torch.randn(16, 5)  # (batch, num_classes)
        >>> cls_target = torch.zeros(16, 5)
        >>> cls_target[:, 0] = 1.0  # 全部为person类
        >>> loss = loss_fn(cls_pred, cls_target)
        >>> print(f"加权损失: {loss.item():.4f}")
        >>>
        >>> # 动态模式：根据训练状态更新权重
        >>> loss_fn = ClassAwareLoss(
        ...     num_classes=5,
        ...     samples_per_class=[200, 5000, 800, 300, 150],
        ...     mode="dynamic",
        ... )
        >>> # 每个epoch结束后更新动态权重
        >>> epoch_metrics = {"class_ap": {0: 0.3, 1: 0.8, 2: 0.5, 3: 0.4, 4: 0.2}}
        >>> loss_fn.update_dynamic_weights(epoch_metrics)
        >>> loss = loss_fn(cls_pred, cls_target)
    """

    def __init__(
        self,
        num_classes: int = 5,
        samples_per_class: Optional[List[int]] = None,
        beta: float = 0.9999,
        focal_gamma: float = 2.0,
        mode: str = "dynamic",
        dynamic_alpha: float = 0.5,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.beta = beta
        self.focal_gamma = focal_gamma
        self.mode = mode
        self.dynamic_alpha = dynamic_alpha

        # 计算静态类别权重
        if samples_per_class is not None:
            assert len(samples_per_class) == num_classes, (
                f"samples_per_class长度({len(samples_per_class)})必须等于"
                f"num_classes({num_classes})"
            )
            static_weights = self.compute_class_weights(samples_per_class)
        else:
            # 未提供样本数时，使用均匀权重
            static_weights = torch.ones(num_classes, dtype=torch.float32)

        # 注册为buffer（随模型保存/加载，但不参与梯度更新）
        self.register_buffer("static_weights", static_weights)
        self.register_buffer("current_weights", static_weights.clone())

        # 动态权重相关状态
        self.register_buffer(
            "class_difficulty",
            torch.zeros(num_classes, dtype=torch.float32),
        )

    def compute_class_weights(self, samples_per_class: List[int]) -> torch.Tensor:
        """计算类别权重（基于有效样本数）

        使用Class Balanced Loss的思想，基于有效样本数计算权重：
            有效样本数 E_n = (1 - β^n) / (1 - β)
            归一化权重 w_n = 1 / E_n

        原理：当某类样本数很多时，新增样本带来的信息增益递减，
        因此"有效样本数"增长速度远慢于实际样本数。
        通过1/E_n作为权重，可以补偿类别不平衡。

        Args:
            samples_per_class: 每个类别的样本数列表

        Returns:
            归一化类别权重，形状 (num_classes,)，和为num_classes

        Example:
            >>> loss_fn = ClassAwareLoss(num_classes=5)
            >>> weights = loss_fn.compute_class_weights([200, 5000, 800, 300, 150])
            >>> print(f"类别权重: {weights}")
            >>> # 少数类权重高，多数类权重低
        """
        samples = torch.tensor(samples_per_class, dtype=torch.float32)
        beta = self.beta

        # 有效样本数: E_n = (1 - β^n) / (1 - β)
        effective_num = 1.0 - torch.pow(beta, samples)
        effective_num = effective_num / (1.0 - beta + 1e-7)

        # 权重: w = 1 / E_n
        weights = 1.0 / (effective_num + 1e-7)

        # 归一化：使权重和为num_classes，保持损失量级不变
        weights = weights / weights.sum() * self.num_classes

        return weights

    def update_dynamic_weights(self, epoch_metrics: Dict) -> None:
        """动态更新类别权重

        根据每个epoch的类别检测难度自适应调整权重。
        检测难度 = 1 - 类别AP，AP越低的类别权重越高。

        动态权重 = 静态权重 * (1 + α * 检测难度)

        这样，在训练过程中，如果某个类别的AP持续偏低，
        其权重会自动增大，迫使模型更关注该类别。

        Args:
            epoch_metrics: epoch训练指标字典，需包含：
                - "class_ap": Dict[int, float]，各类别的AP值
                  例如 {0: 0.3, 1: 0.8, 2: 0.5, 3: 0.4, 4: 0.2}

        Example:
            >>> loss_fn = ClassAwareLoss(num_classes=5, mode="dynamic")
            >>> metrics = {"class_ap": {0: 0.3, 1: 0.8, 2: 0.5, 3: 0.4, 4: 0.2}}
            >>> loss_fn.update_dynamic_weights(metrics)
        """
        if self.mode != "dynamic":
            return

        class_ap = epoch_metrics.get("class_ap", {})

        # 计算类别检测难度: 难度 = 1 - AP
        difficulty = torch.ones(self.num_classes, dtype=torch.float32)
        for cls_id, ap_val in class_ap.items():
            if 0 <= cls_id < self.num_classes:
                difficulty[cls_id] = 1.0 - ap_val

        # 平滑更新难度（EMA，避免剧烈波动）
        ema_momentum = 0.3
        self.class_difficulty = (
            ema_momentum * difficulty
            + (1.0 - ema_momentum) * self.class_difficulty
        )

        # 动态权重 = 静态权重 * (1 + α * 难度)
        dynamic_factor = 1.0 + self.dynamic_alpha * self.class_difficulty
        self.current_weights = self.static_weights * dynamic_factor

        # 归一化
        self.current_weights = (
            self.current_weights / self.current_weights.sum() * self.num_classes
        )

    def _focal_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """计算Focal Loss

        Focal Loss = -α * (1 - p_t)^γ * log(p_t)

        其中p_t为正确类别的预测概率，γ为聚焦参数。
        γ越大，对易分类样本的损失衰减越强，模型更关注难样本。

        Args:
            pred: 预测logits，形状 (..., num_classes)
            target: 目标one-hot标签，形状 (..., num_classes)

        Returns:
            Focal Loss，形状与输入相同（除最后一维被reduce）
        """
        # 计算预测概率
        pred_prob = torch.sigmoid(pred)

        # p_t: 正确类别的预测概率
        p_t = target * pred_prob + (1.0 - target) * (1.0 - pred_prob)

        # Focal调制因子: (1 - p_t)^γ
        focal_weight = (1.0 - p_t) ** self.focal_gamma

        # 基础BCE损失
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")

        # Focal Loss = focal_weight * BCE
        focal_loss = focal_weight * bce

        return focal_loss

    def forward(
        self,
        cls_pred: torch.Tensor,
        cls_target: torch.Tensor,
    ) -> torch.Tensor:
        """计算加权分类损失

        结合Focal Loss和类别权重，计算最终的分类损失。
        流程：
            1. 计算Focal Loss（关注难样本）
            2. 乘以类别权重（关注少数类）
            3. 求和归一化

        Args:
            cls_pred: 分类预测logits，形状 (..., num_classes)
                     训练时通常为 (num_classes, H, W) 或 (num_classes,)
            cls_target: 分类目标one-hot标签，形状与cls_pred相同

        Returns:
            加权分类损失标量

        Example:
            >>> loss_fn = ClassAwareLoss(
            ...     num_classes=5,
            ...     samples_per_class=[200, 5000, 800, 300, 150],
            ... )
            >>> cls_pred = torch.randn(5, requires_grad=True)
            >>> cls_target = torch.zeros(5)
            >>> cls_target[0] = 1.0
            >>> loss = loss_fn(cls_pred, cls_target)
            >>> loss.backward()
        """
        # 确保形状一致
        assert cls_pred.shape == cls_target.shape, (
            f"预测和目标形状不匹配: {cls_pred.shape} vs {cls_target.shape}"
        )

        # Step 1: 计算Focal Loss
        focal_loss = self._focal_loss(cls_pred, cls_target)

        # Step 2: 应用类别权重
        # current_weights形状为 (num_classes,)，需要广播到focal_loss的形状
        weights = self.current_weights.to(cls_pred.device)

        # 根据输入维度确定广播方式
        if focal_loss.dim() == 1:
            # 一维: (num_classes,)
            weighted_loss = focal_loss * weights
        elif focal_loss.dim() == 3:
            # 三维: (num_classes, H, W)
            weighted_loss = focal_loss * weights.view(-1, 1, 1)
        else:
            # 其他: 尝试广播到最后一维
            shape = [1] * (focal_loss.dim() - 1)
            weighted_loss = focal_loss * weights.view(-1, *shape)

        # Step 3: 求和归一化
        # 只对正样本位置求平均（避免大量负样本稀释损失）
        num_pos = cls_target.sum().clamp(min=1.0)
        loss = weighted_loss.sum() / num_pos

        return loss

    def get_weight_info(self) -> Dict:
        """获取当前权重信息（用于日志记录和可视化）

        Returns:
            权重信息字典，包含：
                - static_weights: 静态权重
                - current_weights: 当前权重
                - class_difficulty: 类别难度
                - mode: 当前模式
        """
        return {
            "static_weights": self.static_weights.tolist(),
            "current_weights": self.current_weights.tolist(),
            "class_difficulty": self.class_difficulty.tolist(),
            "mode": self.mode,
        }