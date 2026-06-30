"""
YOLOv11改进检测模型

组装完整的水上救援目标检测模型：
    Backbone(CSPDarknet) → Neck(BiFPN+CBAM) → Head(DecoupledHead)

支持：
    - 前向传播（训练/推理模式）
    - 损失计算（CIoU Loss + BCE/ClassAware Loss + DFL Loss）
    - 后处理（NMS）
    - 加载预训练权重（部分匹配加载）
    - 模型参数量与FLOPs统计
    - 自适应锚框生成（AutoAnchor）
    - 类别感知损失加权（ClassAwareLoss）
    - 时序一致性推理（TemporalEnsemble）

检测类别：person(0), boat(1), surfboard(2), wood(3), life_buoy(4), NUM_CLASSES=5
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .auto_anchor import AutoAnchor
from .backbone import CSPDarknet
from .bifpn import BiFPN
from .cbam import CBAM
from .class_aware_loss import ClassAwareLoss
from .config import NUM_CLASSES as _DEFAULT_NUM_CLASSES
from .decoupled_head import DecoupledHead, MultiScaleHead


class YOLOv11WaterRescue(nn.Module):
    """YOLOv11水上救援改进检测模型

    针对水上救援场景优化的YOLOv11检测模型，主要改进：
    1. 使用BiFPN替代PANet进行更高效的多尺度特征融合
    2. 在BiFPN输出后插入CBAM注意力模块增强关键特征
    3. 使用解耦检测头避免分类和回归任务的特征竞争
    4. 支持DFL（Distribution Focal Loss）进行更精确的边界框回归
    5. 自适应锚框（AutoAnchor）：基于k-means++聚类+遗传算法学习最优锚框
    6. 类别感知损失加权（ClassAwareLoss）：解决类别不平衡问题
    7. 时序一致性推理（TemporalEnsemble）：视频流检测平滑

    模型流程:
        Input(B,3,640,640)
        → CSPDarknet → P3(B,64,80,80), P4(B,128,40,40), P5(B,256,20,20)
        → BiFPN → P3(B,256,80,80), P4(B,256,40,40), P5(B,256,20,20)
        → CBAM×3 → P3(B,256,80,80), P4(B,256,40,40), P5(B,256,20,20)
        → DecoupledHead×3 → cls/reg/obj predictions

    Args:
        num_classes: 检测类别数，默认5
        depth_multiple: 骨干网络深度乘子，默认0.25
        width_multiple: 骨干网络宽度乘子，默认0.50
        bifpn_out_channels: BiFPN输出通道数，默认256
        bifpn_num_layers: BiFPN堆叠层数，默认2
        bifpn_epsilon: BiFPN加权融合epsilon，默认1e-4
        cbam_reduction_ratio: CBAM通道注意力压缩比，默认16
        cbam_spatial_kernel: CBAM空间注意力核大小，默认7
        head_hidden_channels: 检测头隐藏通道数，默认256
        dfl_bins: DFL的bin数，默认16
        box_weight: CIoU损失权重，默认7.5
        cls_weight: 分类损失权重，默认0.5
        dfl_weight: DFL损失权重，默认1.5
        obj_weight: 目标性损失权重，默认1.0
        conf_threshold: NMS置信度阈值，默认0.25
        iou_threshold: NMS IoU阈值，默认0.45
        max_det: 最大检测数，默认300
        use_auto_anchor: 是否使用自适应锚框，默认True
        use_class_aware_loss: 是否使用类别感知损失加权，默认True
        samples_per_class: 各类别样本数列表，用于ClassAwareLoss
        class_aware_beta: ClassAwareLoss的β参数，默认0.9999
        class_aware_focal_gamma: ClassAwareLoss的Focal γ参数，默认2.0
        class_aware_mode: ClassAwareLoss模式，"static"或"dynamic"，默认"dynamic"

    Example:
        >>> model = YOLOv11WaterRescue()
        >>> x = torch.randn(1, 3, 640, 640)
        >>> outputs = model(x)
        >>> for k, v in outputs.items():
        ...     if isinstance(v, list):
        ...         print(k, [t.shape for t in v])
    """

    def __init__(
        self,
        num_classes: int = _DEFAULT_NUM_CLASSES,
        depth_multiple: float = 0.25,
        width_multiple: float = 0.50,
        bifpn_out_channels: int = 256,
        bifpn_num_layers: int = 2,
        bifpn_epsilon: float = 1e-4,
        cbam_reduction_ratio: int = 16,
        cbam_spatial_kernel: int = 7,
        head_hidden_channels: int = 256,
        dfl_bins: int = 16,
        box_weight: float = 7.5,
        cls_weight: float = 0.5,
        dfl_weight: float = 1.5,
        obj_weight: float = 1.0,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_det: int = 300,
        use_auto_anchor: bool = True,
        use_class_aware_loss: bool = True,
        samples_per_class: Optional[List[int]] = None,
        class_aware_beta: float = 0.9999,
        class_aware_focal_gamma: float = 2.0,
        class_aware_mode: str = "dynamic",
        input_size: int = 640,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.dfl_bins = dfl_bins
        self.input_size = input_size  # 模型输入图像尺寸，从参数传入
        self.use_auto_anchor = use_auto_anchor
        self.use_class_aware_loss = use_class_aware_loss

        # 保存损失和NMS配置
        self.loss_config = {
            "box_weight": box_weight,
            "cls_weight": cls_weight,
            "dfl_weight": dfl_weight,
            "obj_weight": obj_weight,
        }
        self.nms_config = {
            "conf_threshold": conf_threshold,
            "iou_threshold": iou_threshold,
            "max_det": max_det,
        }

        # === Backbone: CSPDarknet ===
        self.backbone = CSPDarknet(
            depth_multiple=depth_multiple,
            width_multiple=width_multiple,
        )
        backbone_out_channels = self.backbone.get_out_channels()  # [P3_ch, P4_ch, P5_ch]

        # === Neck: BiFPN ===
        self.bifpn = BiFPN(
            in_channels_list=backbone_out_channels,
            out_channels=bifpn_out_channels,
            num_layers=bifpn_num_layers,
            epsilon=bifpn_epsilon,
        )
        neck_out_channels = self.bifpn.get_out_channels()

        # === Neck: CBAM (每个尺度一个) ===
        self.cbam_p3 = CBAM(
            channels=neck_out_channels,
            reduction_ratio=cbam_reduction_ratio,
            spatial_kernel_size=cbam_spatial_kernel,
        )
        self.cbam_p4 = CBAM(
            channels=neck_out_channels,
            reduction_ratio=cbam_reduction_ratio,
            spatial_kernel_size=cbam_spatial_kernel,
        )
        self.cbam_p5 = CBAM(
            channels=neck_out_channels,
            reduction_ratio=cbam_reduction_ratio,
            spatial_kernel_size=cbam_spatial_kernel,
        )

        # === Head: 多尺度解耦检测头 ===
        self.head = MultiScaleHead(
            in_channels=neck_out_channels,
            num_classes=num_classes,
            hidden_channels=head_hidden_channels,
            reg_channels=4,
            dfl_bins=dfl_bins,
        )

        # DFL投影权重（固定的线性分布）
        self._init_dfl_project()

        # === 自适应锚框（AutoAnchor） ===
        self.auto_anchor_generator = AutoAnchor(
            num_anchors=9,
            img_size=self.input_size,
            verbose=True,
        ) if self.use_auto_anchor else None

        # === 类别感知损失加权（ClassAwareLoss） ===
        self.class_aware_loss = ClassAwareLoss(
            num_classes=num_classes,
            samples_per_class=samples_per_class,
            beta=class_aware_beta,
            focal_gamma=class_aware_focal_gamma,
            mode=class_aware_mode,
        ) if self.use_class_aware_loss else None

    def _init_dfl_project(self):
        """初始化DFL投影权重

        DFL将回归目标建模为离散分布，使用线性间隔的投影权重。
        例如dfl_bins=16时，权重为[0,1,2,...,15]/15。
        """
        dfl_bins = self.dfl_bins
        # 注册为buffer（不参与梯度更新，但会随模型保存/加载）
        self.register_buffer(
            "dfl_project",
            torch.arange(dfl_bins, dtype=torch.float32).view(1, -1, 1, 1) / (dfl_bins - 1),
        )

    def forward(
        self, x: torch.Tensor, targets: Optional[List[Dict]] = None
    ) -> Dict:
        """前向传播

        Args:
            x: 输入图像张量，形状 (B, 3, H, W)
            targets: 训练目标列表（仅训练时使用），
                     每个元素为字典 {'boxes': (N,4), 'labels': (N,)}

        Returns:
            训练模式:
                - 'loss': 总损失标量
                - 'loss_box': 边界框损失
                - 'loss_cls': 分类损失
                - 'loss_dfl': DFL损失
                - 'loss_obj': 目标性损失
            推理模式:
                - 'detections': 检测结果列表，每个 (N_det, 6) [x1,y1,x2,y2,conf,cls]
                - 'cls': 分类预测列表
                - 'reg': 回归预测列表
                - 'obj': 目标性预测列表
        """
        # Backbone
        p3, p4, p5 = self.backbone(x)

        # BiFPN
        p3, p4, p5 = self.bifpn(p3, p4, p5)

        # CBAM
        p3 = self.cbam_p3(p3)
        p4 = self.cbam_p4(p4)
        p5 = self.cbam_p5(p5)

        # Head
        head_outputs = self.head([p3, p4, p5])

        if self.training and targets is not None:
            # 训练模式：计算损失
            losses = self._compute_loss(head_outputs, targets)
            return losses
        else:
            # 推理模式：后处理
            results = self._postprocess(head_outputs)
            return results

    def _compute_loss(
        self, head_outputs: Dict, targets: List[Dict]
    ) -> Dict:
        cls_preds = head_outputs["cls"]
        reg_preds = head_outputs["reg"]
        obj_preds = head_outputs["obj"]

        device = cls_preds[0].device
        cfg = self.loss_config

        loss_box = torch.tensor(0.0, device=device, requires_grad=True)
        loss_cls = torch.tensor(0.0, device=device, requires_grad=True)
        loss_dfl = torch.tensor(0.0, device=device, requires_grad=True)
        loss_obj = torch.tensor(0.0, device=device, requires_grad=True)
        num_pos = 0

        batch_size = cls_preds[0].shape[0]

        for b in range(batch_size):
            batch_targets = targets[b]
            if batch_targets["boxes"].numel() == 0:
                continue

            gt_boxes = batch_targets["boxes"].to(device)
            gt_labels = batch_targets["labels"].to(device)

            for scale_idx in range(len(cls_preds)):
                cls_pred = cls_preds[scale_idx][b]
                reg_pred = reg_preds[scale_idx][b]
                obj_pred = obj_preds[scale_idx][b]

                h, w = cls_pred.shape[1], cls_pred.shape[2]
                stride = self.input_size // h

                grid_y, grid_x = torch.meshgrid(
                    torch.arange(h, device=device, dtype=torch.float32),
                    torch.arange(w, device=device, dtype=torch.float32),
                    indexing="ij",
                )

                # gt_boxes是归一化的xyxy格式(0-1)，需要先转换为像素坐标
                gt_cx = (gt_boxes[:, 0] + gt_boxes[:, 2]) / 2 * self.input_size
                gt_cy = (gt_boxes[:, 1] + gt_boxes[:, 3]) / 2 * self.input_size
                gt_grid_x = (gt_cx / stride).long().clamp(0, w - 1)
                gt_grid_y = (gt_cy / stride).long().clamp(0, h - 1)

                pos_mask = torch.zeros(h, w, dtype=torch.bool, device=device)
                for gi in range(len(gt_boxes)):
                    gx, gy = gt_grid_x[gi], gt_grid_y[gi]
                    pos_mask[gy, gx] = True

                obj_target = pos_mask.float().unsqueeze(0)

                loss_obj = loss_obj + F.binary_cross_entropy_with_logits(
                    obj_pred, obj_target, reduction="sum"
                )

                pos_indices = pos_mask.nonzero(as_tuple=False)
                if pos_indices.numel() == 0:
                    continue

                for pos in pos_indices:
                    py, px = pos[0].item(), pos[1].item()
                    num_pos += 1

                    dists = (gt_grid_x - px) ** 2 + (gt_grid_y - py) ** 2
                    gt_idx = dists.argmin()

                    cls_target = torch.zeros(self.num_classes, device=device)
                    cls_target[gt_labels[gt_idx]] = 1.0

                    # 分类损失：使用ClassAwareLoss或标准BCE
                    if self.use_class_aware_loss and self.class_aware_loss is not None:
                        loss_cls = loss_cls + self.class_aware_loss(
                            cls_pred[:, py, px].unsqueeze(0),
                            cls_target.unsqueeze(0),
                        )
                    else:
                        loss_cls = loss_cls + F.binary_cross_entropy_with_logits(
                            cls_pred[:, py, px], cls_target, reduction="sum"
                        )

                    gt_box = gt_boxes[gt_idx]
                    # 将归一化坐标转换为像素坐标
                    gt_box_pixel = gt_box * self.input_size
                    grid_center_x = px * stride + stride / 2
                    grid_center_y = py * stride + stride / 2

                    l = grid_center_x - gt_box_pixel[0]
                    t = grid_center_y - gt_box_pixel[1]
                    r = gt_box_pixel[2] - grid_center_x
                    b_val = gt_box_pixel[3] - grid_center_y

                    ltrb_target = torch.stack([l, t, r, b_val]).clamp(min=0) / stride

                    reg_pred_pixel = reg_pred[:, py, px]
                    reg_pred_pixel = reg_pred_pixel.view(4, self.dfl_bins)

                    pred_ltrb = F.softmax(reg_pred_pixel, dim=1)
                    pred_ltrb = (pred_ltrb * self.dfl_project.squeeze()).sum(dim=1)

                    ciou = self._compute_ciou(
                        pred_ltrb.unsqueeze(0), ltrb_target.unsqueeze(0)
                    )
                    loss_box = loss_box + (1.0 - ciou).sum()

                    loss_dfl = loss_dfl + self._compute_dfl_loss(
                        reg_pred_pixel.unsqueeze(0),
                        ltrb_target.unsqueeze(0).long().clamp(0, self.dfl_bins - 1),
                    )

        num_pos = max(num_pos, 1)
        num_pos_t = torch.tensor(float(num_pos), device=device)
        obj_denom = torch.tensor(float(batch_size * sum(p.shape[2] * p.shape[3] for p in cls_preds)), device=device)

        total_loss = (
            cfg["box_weight"] * loss_box / num_pos_t
            + cfg["cls_weight"] * loss_cls / num_pos_t
            + cfg["dfl_weight"] * loss_dfl / num_pos_t
            + cfg["obj_weight"] * loss_obj / obj_denom
        )

        return {
            "loss": total_loss,
            "loss_box": loss_box / num_pos_t,
            "loss_cls": loss_cls / num_pos_t,
            "loss_dfl": loss_dfl / num_pos_t,
            "loss_obj": loss_obj / obj_denom,
        }

    @staticmethod
    def _compute_ciou(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """计算CIoU

        Args:
            pred: 预测ltrb，形状 (N, 4)
            target: 目标ltrb，形状 (N, 4)

        Returns:
            CIoU值，形状 (N,)
        """
        # 转换为xyxy
        pred_x1 = -pred[:, 0]
        pred_y1 = -pred[:, 1]
        pred_x2 = pred[:, 2]
        pred_y2 = pred[:, 3]

        target_x1 = -target[:, 0]
        target_y1 = -target[:, 1]
        target_x2 = target[:, 2]
        target_y2 = target[:, 3]

        # 交集
        inter_x1 = torch.max(pred_x1, target_x1)
        inter_y1 = torch.max(pred_y1, target_y1)
        inter_x2 = torch.min(pred_x2, target_x2)
        inter_y2 = torch.min(pred_y2, target_y2)
        inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

        # 各自面积
        pred_area = (pred_x2 - pred_x1) * (pred_y2 - pred_y1)
        target_area = (target_x2 - target_x1) * (target_y2 - target_y1)
        union_area = pred_area + target_area - inter_area + 1e-7

        iou = inter_area / union_area

        # 中心点距离
        pred_cx = (pred_x1 + pred_x2) / 2
        pred_cy = (pred_y1 + pred_y2) / 2
        target_cx = (target_x1 + target_x2) / 2
        target_cy = (target_y1 + target_y2) / 2
        center_dist = (pred_cx - target_cx) ** 2 + (pred_cy - target_cy) ** 2

        # 对角线距离
        diag_x1 = torch.min(pred_x1, target_x1)
        diag_y1 = torch.min(pred_y1, target_y1)
        diag_x2 = torch.max(pred_x2, target_x2)
        diag_y2 = torch.max(pred_y2, target_y2)
        diag_dist = (diag_x2 - diag_x1) ** 2 + (diag_y2 - diag_y1) ** 2 + 1e-7

        # 宽高比
        pred_w = pred_x2 - pred_x1
        pred_h = pred_y2 - pred_y1
        target_w = target_x2 - target_x1
        target_h = target_y2 - target_y1

        v = (4 / math.pi ** 2) * (torch.atan(target_w / (target_h + 1e-7)) - torch.atan(pred_w / (pred_h + 1e-7))) ** 2
        alpha = v / (1 - iou + v + 1e-7)

        ciou = iou - center_dist / diag_dist - alpha * v
        return ciou.clamp(min=-1.0, max=1.0)

    def _compute_dfl_loss(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """计算DFL损失

        Args:
            pred: DFL预测，形状 (N, 4, dfl_bins)
            target: 目标整数值，形状 (N, 4)

        Returns:
            DFL损失标量
        """
        target = target.clamp(0, self.dfl_bins - 1 - 1e-6)
        tl = target.long()
        tr = tl + 1
        tr = tr.clamp(max=self.dfl_bins - 1)
        dl = 1.0 - (target - tl.float())
        dr = target - tl.float()

        loss = (
            F.cross_entropy(pred.view(-1, self.dfl_bins), tl.view(-1), reduction="none").view(target.shape) * dl
            + F.cross_entropy(pred.view(-1, self.dfl_bins), tr.view(-1), reduction="none").view(target.shape) * dr
        )
        return loss.mean()

    def _postprocess(self, head_outputs: Dict) -> Dict:
        """推理后处理：解码预测框 + NMS

        Args:
            head_outputs: 检测头输出

        Returns:
            推理结果字典
        """
        cls_preds = head_outputs["cls"]
        reg_preds = head_outputs["reg"]
        obj_preds = head_outputs["obj"]

        cfg = self.nms_config
        all_detections = []

        batch_size = cls_preds[0].shape[0]

        for b in range(batch_size):
            batch_boxes = []
            batch_scores = []
            batch_labels = []

            for scale_idx in range(len(cls_preds)):
                cls_pred = cls_preds[scale_idx][b]  # (num_classes, H, W)
                reg_pred = reg_preds[scale_idx][b]  # (4*dfl_bins, H, W)
                obj_pred = obj_preds[scale_idx][b]  # (1, H, W)

                h, w = cls_pred.shape[1], cls_pred.shape[2]
                stride = self.input_size // h

                # 生成网格
                grid_y, grid_x = torch.meshgrid(
                    torch.arange(h, device=cls_pred.device, dtype=torch.float32),
                    torch.arange(w, device=cls_pred.device, dtype=torch.float32),
                    indexing="ij",
                )

                # 目标性分数
                obj_score = torch.sigmoid(obj_pred[0])  # (H, W)

                # 分类分数
                cls_score = torch.sigmoid(cls_pred)  # (num_classes, H, W)

                # 综合分数
                scores = cls_score * obj_score.unsqueeze(0)  # (num_classes, H, W)

                # DFL解码回归值
                reg_pred = reg_pred.view(4, self.dfl_bins, h, w)
                reg_pred = F.softmax(reg_pred, dim=1)
                ltrb = (reg_pred * self.dfl_project).sum(dim=1) * stride  # (4, H, W)

                # 转换为xyxy
                cx = grid_x * stride + stride / 2
                cy = grid_y * stride + stride / 2

                x1 = cx - ltrb[0]
                y1 = cy - ltrb[1]
                x2 = cx + ltrb[2]
                y2 = cy + ltrb[3]

                boxes = torch.stack([x1, y1, x2, y2], dim=-1)  # (H, W, 4)

                # 展平
                boxes = boxes.reshape(-1, 4)
                scores = scores.permute(1, 2, 0).reshape(-1, self.num_classes)

                # 过滤低置信度
                max_scores, labels = scores.max(dim=1)
                keep = max_scores > cfg["conf_threshold"]

                if keep.any():
                    batch_boxes.append(boxes[keep])
                    batch_scores.append(max_scores[keep])
                    batch_labels.append(labels[keep])

            if batch_boxes:
                boxes = torch.cat(batch_boxes, dim=0)
                scores = torch.cat(batch_scores, dim=0)
                labels = torch.cat(batch_labels, dim=0)

                # NMS（按类别）
                keep_indices = self._nms(boxes, scores, labels, cfg["iou_threshold"])
                boxes = boxes[keep_indices][: cfg["max_det"]]
                scores = scores[keep_indices][: cfg["max_det"]]
                labels = labels[keep_indices][: cfg["max_det"]]

                # 拼接为 (N, 6): [x1, y1, x2, y2, conf, cls]
                detection = torch.cat(
                    [boxes, scores.unsqueeze(-1), labels.float().unsqueeze(-1)], dim=-1
                )
            else:
                detection = torch.zeros(0, 6, device=cls_preds[0].device)

            all_detections.append(detection)

        return {
            "detections": all_detections,
            "cls": cls_preds,
            "reg": reg_preds,
            "obj": obj_preds,
        }

    @staticmethod
    def _nms(
        boxes: torch.Tensor,
        scores: torch.Tensor,
        labels: torch.Tensor,
        iou_threshold: float,
    ) -> torch.Tensor:
        """按类别执行NMS（使用torchvision加速）

        Args:
            boxes: 边界框 (N, 4) xyxy格式
            scores: 置信度 (N,)
            labels: 类别标签 (N,)
            iou_threshold: IoU阈值

        Returns:
            保留的索引
        """
        try:
            from torchvision.ops import nms as tv_nms
            # torchvision NMS不支持按类别，通过偏移框实现
            max_coord = boxes.max()
            offsets = labels.float() * (max_coord + 1)
            boxes_offset = boxes + offsets.unsqueeze(1)
            keep = tv_nms(boxes_offset, scores, iou_threshold)
            return keep
        except ImportError:
            # 回退到纯PyTorch实现
            keep = []
            unique_labels = labels.unique()

            for cls in unique_labels:
                cls_mask = labels == cls
                cls_indices = torch.where(cls_mask)[0]
                cls_boxes = boxes[cls_mask]
                cls_scores = scores[cls_mask]

                # 按分数排序
                _, order = cls_scores.sort(descending=True)

                # 标记保留的框
                suppressed = torch.zeros(len(cls_boxes), dtype=torch.bool, device=boxes.device)

                for i_idx in range(len(order)):
                    if suppressed[i_idx]:
                        continue
                    i = order[i_idx].item()
                    keep.append(cls_indices[i])

                    # 与后续框计算IoU
                    for j_idx in range(i_idx + 1, len(order)):
                        if suppressed[j_idx]:
                            continue
                        j = order[j_idx].item()

                        # 计算IoU
                        xx1 = torch.max(cls_boxes[i, 0], cls_boxes[j, 0])
                        yy1 = torch.max(cls_boxes[i, 1], cls_boxes[j, 1])
                        xx2 = torch.min(cls_boxes[i, 2], cls_boxes[j, 2])
                        yy2 = torch.min(cls_boxes[i, 3], cls_boxes[j, 3])

                        inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
                        area_i = (cls_boxes[i, 2] - cls_boxes[i, 0]) * (cls_boxes[i, 3] - cls_boxes[i, 1])
                        area_j = (cls_boxes[j, 2] - cls_boxes[j, 0]) * (cls_boxes[j, 3] - cls_boxes[j, 1])
                        iou = inter / (area_i + area_j - inter + 1e-7)

                        if iou > iou_threshold:
                            suppressed[j_idx] = True

            if keep:
                return torch.stack(keep)
            else:
                return torch.tensor([], dtype=torch.long, device=boxes.device)

    def _build_key_mapping(self) -> Dict:
        """构建ultralytics权重键名到本模型键名的映射

        ultralytics YOLOv11的层编号与本模型的命名对应关系：
            0: stem (CBS 3->ch0)           -> backbone.stem
            1: stage1_down (CBS ch0->ch1)  -> backbone.stage1_down
            2: stage1_c2f (C2f)            -> backbone.stage1_c2f
            3: stage2_down (CBS ch1->ch2)  -> backbone.stage2_down
            4: stage2_c2f (C2f)            -> backbone.stage2_c2f
            5: stage3_down (CBS ch2->ch3)  -> backbone.stage3_down
            6: stage3_c2f (C2f)            -> backbone.stage3_c2f
            7: stage4_down (CBS ch3->ch4)  -> backbone.stage4_down
            8: stage4_c2f (C2f)            -> backbone.stage4_c2f
            9: stage4_sppf (SPPF)          -> backbone.stage4_sppf

        Returns:
            键名映射字典 {ultralytics_key: our_key}
        """
        mapping = {}
        layer_map = {
            "0": "backbone.stem",
            "1": "backbone.stage1_down",
            "2": "backbone.stage1_c2f",
            "3": "backbone.stage2_down",
            "4": "backbone.stage2_c2f",
            "5": "backbone.stage3_down",
            "6": "backbone.stage3_c2f",
            "7": "backbone.stage4_down",
            "8": "backbone.stage4_c2f",
            "9": "backbone.stage4_sppf",
        }

        # 获取本模型的键名
        model_keys = set(self.state_dict().keys())

        # 对每个ultralytics层编号，尝试映射到本模型
        for ul_idx, our_prefix in layer_map.items():
            # 找到本模型中以our_prefix开头的所有键
            for mk in model_keys:
                if mk.startswith(our_prefix + "."):
                    # 提取后缀（如 conv.weight, bn.weight 等）
                    suffix = mk[len(our_prefix) + 1:]
                    # 构建ultralytics键名
                    ul_key = f"{ul_idx}.{suffix}"
                    mapping[ul_key] = mk

        return mapping

    def load_pretrained(self, pretrained_path: str, verbose: bool = True) -> None:
        """加载预训练权重（部分匹配加载 + 通道自适应）

        支持形状不完全匹配的权重加载：
        - 形状完全匹配：直接加载
        - 卷积权重形状不匹配：截取/填充通道（部分迁移学习）
        - BN参数形状不匹配：截取/填充通道
        适用于从YOLOv11官方预训练权重迁移学习到改进模型。
        支持ultralytics格式的权重文件。

        Args:
            pretrained_path: 预训练权重文件路径
            verbose: 是否打印加载信息
        """
        try:
            ckpt = torch.load(pretrained_path, map_location="cpu", weights_only=False)

            # 处理ultralytics格式的权重文件
            if hasattr(ckpt, "state_dict"):
                state_dict = ckpt.state_dict()
            elif hasattr(ckpt, "float"):
                # ultralytics模型对象
                state_dict = ckpt.float().state_dict()
            elif isinstance(ckpt, dict):
                if "model" in ckpt:
                    model_obj = ckpt["model"]
                    if hasattr(model_obj, "state_dict"):
                        state_dict = model_obj.state_dict()
                    elif hasattr(model_obj, "float"):
                        state_dict = model_obj.float().state_dict()
                    elif isinstance(model_obj, dict):
                        state_dict = model_obj
                    else:
                        # 尝试直接获取
                        state_dict = {}
                        if verbose:
                            print(f"[Pretrained] 无法解析模型对象类型: {type(model_obj)}")
                        return
                elif "state_dict" in ckpt:
                    state_dict = ckpt["state_dict"]
                else:
                    state_dict = ckpt
            else:
                if verbose:
                    print(f"[Pretrained] 不支持的权重格式: {type(ckpt)}")
                return

            model_dict = self.state_dict()
            loaded_keys = []
            adapted_keys = []
            skipped_keys = []

            # 构建ultralytics键名到本模型的映射
            key_mapping = self._build_key_mapping()

            for k, v in state_dict.items():
                # 去除可能的module.前缀和model.前缀
                k_clean = k.replace("module.", "")
                if k_clean.startswith("model."):
                    k_clean = k_clean[6:]  # 去除"model."前缀

                # 尝试直接匹配
                target_key = k_clean
                if target_key not in model_dict:
                    # 尝试通过映射表匹配
                    target_key = key_mapping.get(k_clean, k_clean)

                if target_key in model_dict:
                    if v.shape == model_dict[target_key].shape:
                        # 形状完全匹配，直接加载
                        model_dict[target_key] = v
                        loaded_keys.append(target_key)
                    else:
                        # 形状不匹配，尝试通道自适应加载
                        adapted_v = self._adapt_weight(v, model_dict[target_key], target_key)
                        if adapted_v is not None:
                            model_dict[target_key] = adapted_v
                            adapted_keys.append(
                                f"{target_key}: {v.shape} -> {model_dict[target_key].shape}"
                            )
                        else:
                            skipped_keys.append(
                                f"{k_clean}->{target_key}: shape mismatch "
                                f"{v.shape} vs {model_dict[target_key].shape}"
                            )
                else:
                    skipped_keys.append(f"{k_clean}: not found in model")

            self.load_state_dict(model_dict)

            if verbose:
                print(f"[Pretrained] 完全匹配加载 {len(loaded_keys)} 个权重")
                print(f"[Pretrained] 通道自适应加载 {len(adapted_keys)} 个权重")
                if adapted_keys:
                    print(f"[Pretrained] 自适应详情:")
                    for ak in adapted_keys[:15]:
                        print(f"  - {ak}")
                    if len(adapted_keys) > 15:
                        print(f"  ... 还有 {len(adapted_keys) - 15} 个")
                if skipped_keys:
                    print(f"[Pretrained] 跳过 {len(skipped_keys)} 个不匹配的权重")
                    for sk in skipped_keys[:10]:
                        print(f"  - {sk}")
                    if len(skipped_keys) > 10:
                        print(f"  ... 还有 {len(skipped_keys) - 10} 个")
                total_loaded = len(loaded_keys) + len(adapted_keys)
                print(f"[Pretrained] 总计加载 {total_loaded}/{len(state_dict)} 个权重")

        except FileNotFoundError:
            print(f"[Pretrained] 未找到预训练权重: {pretrained_path}")
        except Exception as e:
            print(f"[Pretrained] 加载预训练权重失败: {e}")

    @staticmethod
    def _adapt_weight(
        src: torch.Tensor,
        dst_ref: torch.Tensor,
        key: str,
    ) -> Optional[torch.Tensor]:
        """通道自适应权重加载

        当源权重和目标权重形状不匹配时，通过截取/填充通道实现部分迁移学习。
        - 卷积权重(out_ch, in_ch, kH, kW): 截取/填充输出和输入通道
        - BN参数(ch,): 截取/填充通道
        - 偏置(ch,)或(1,): 截取/填充

        Args:
            src: 源权重张量
            dst_ref: 目标权重张量（仅参考形状）
            key: 参数键名

        Returns:
            适配后的权重张量，或None（无法适配时）
        """
        dst_shape = dst_ref.shape
        src_shape = src.shape

        # 只处理维度数相同的情况
        if len(src_shape) != len(dst_shape):
            return None

        # 1D参数（BN weight/bias/running_mean/running_var等）
        if len(src_shape) == 1:
            src_ch = src_shape[0]
            dst_ch = dst_shape[0]
            if src_ch == dst_ch:
                return src.clone()
            result = dst_ref.clone()
            min_ch = min(src_ch, dst_ch)
            result[:min_ch] = src[:min_ch]
            # 超出部分保持目标初始化值
            return result

        # 4D参数（卷积权重 out_ch, in_ch, kH, kW）
        if len(src_shape) == 4:
            src_out, src_in, kH, kW = src_shape
            dst_out, dst_in, _, _ = dst_shape
            # 卷积核大小必须匹配
            if kH != dst_shape[2] or kW != dst_shape[3]:
                return None
            result = dst_ref.clone()
            # 截取/填充输出通道
            min_out = min(src_out, dst_out)
            # 截取/填充输入通道
            min_in = min(src_in, dst_in)
            result[:min_out, :min_in, :, :] = src[:min_out, :min_in, :, :]
            return result

        # 2D参数（线性层权重等）- 截取/填充
        if len(src_shape) == 2:
            src_r, src_c = src_shape
            dst_r, dst_c = dst_shape
            result = dst_ref.clone()
            min_r = min(src_r, dst_r)
            min_c = min(src_c, dst_c)
            result[:min_r, :min_c] = src[:min_r, :min_c]
            return result

        return None

    def get_model_info(self) -> Dict:
        """获取模型参数量与FLOPs统计

        Returns:
            包含参数量、FLOPs等信息的字典
        """
        # 参数量统计
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        # 各模块参数量
        backbone_params = sum(p.numel() for p in self.backbone.parameters())
        bifpn_params = sum(p.numel() for p in self.bifpn.parameters())
        cbam_params = sum(
            p.numel()
            for p in list(self.cbam_p3.parameters())
            + list(self.cbam_p4.parameters())
            + list(self.cbam_p5.parameters())
        )
        head_params = sum(p.numel() for p in self.head.parameters())

        # FLOPs估算（使用thop库，如果可用）
        flops_info = "N/A"
        try:
            from thop import profile

            dummy_input = torch.randn(1, 3, 640, 640)
            self.eval()
            flops, _ = profile(self, inputs=(dummy_input,), verbose=False)
            flops_info = f"{flops / 1e9:.2f} GFLOPs"
        except ImportError:
            pass
        except Exception:
            pass

        return {
            "total_params": total_params,
            "total_params_M": f"{total_params / 1e6:.2f}M",
            "trainable_params": trainable_params,
            "trainable_params_M": f"{trainable_params / 1e6:.2f}M",
            "backbone_params_M": f"{backbone_params / 1e6:.2f}M",
            "bifpn_params_M": f"{bifpn_params / 1e6:.2f}M",
            "cbam_params_M": f"{cbam_params / 1e6:.2f}M",
            "head_params_M": f"{head_params / 1e6:.2f}M",
            "flops": flops_info,
            "num_classes": self.num_classes,
            "dfl_bins": self.dfl_bins,
            "use_auto_anchor": self.use_auto_anchor,
            "use_class_aware_loss": self.use_class_aware_loss,
        }

    def generate_auto_anchor(
        self,
        dataset: np.ndarray,
        kmeans_iter: int = 1000,
        ga_generations: int = 1000,
    ) -> np.ndarray:
        """生成自适应锚框

        基于训练集标注数据，使用k-means++聚类+遗传算法
        自动学习最优锚框尺寸。

        Args:
            dataset: 真实框宽高数据，形状 (N, 2)，每行 [w, h]
            kmeans_iter: k-means最大迭代次数，默认1000
            ga_generations: 遗传算法代数，默认1000

        Returns:
            自适应锚框，形状 (9, 2)，每行 [w, h]

        Example:
            >>> model = YOLOv11WaterRescue(use_auto_anchor=True)
            >>> # 从标注数据生成锚框
            >>> annotations = np.random.rand(1000, 2) * 300
            >>> anchors = model.generate_auto_anchor(annotations)
            >>> print(f"自适应锚框: {anchors}")
        """
        if self.auto_anchor_generator is None:
            print("[AutoAnchor] 自适应锚框未启用，先初始化AutoAnchor")
            self.auto_anchor_generator = AutoAnchor(
                num_anchors=9, img_size=self.input_size
            )
            self.use_auto_anchor = True

        return self.auto_anchor_generator.auto_anchor(
            dataset, kmeans_iter=kmeans_iter, ga_generations=ga_generations
        )

    def update_class_weights(self, epoch_metrics: Dict) -> None:
        """更新类别感知损失的动态权重

        在每个epoch结束后调用，根据各类别的检测难度
        动态调整损失权重，使模型更关注难检测的类别。

        Args:
            epoch_metrics: epoch训练指标字典，需包含：
                - "class_ap": Dict[int, float]，各类别的AP值

        Example:
            >>> model = YOLOv11WaterRescue(use_class_aware_loss=True)
            >>> # 每个epoch结束后更新权重
            >>> metrics = {"class_ap": {0: 0.3, 1: 0.8, 2: 0.5, 3: 0.4, 4: 0.2}}
            >>> model.update_class_weights(metrics)
        """
        if self.class_aware_loss is not None:
            self.class_aware_loss.update_dynamic_weights(epoch_metrics)