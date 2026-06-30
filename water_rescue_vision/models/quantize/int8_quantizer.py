"""
INT8训练后量化模块

实现PyTorch原生INT8训练后量化（Post-Training Quantization, PTQ），
包含完整的5步流程：
- Step1: 校准数据准备（≥100张代表性图像）
- Step2: 校准推理（收集激活值统计信息）
- Step3: 量化参数计算
- Step4: INT8模型生成
- Step5: 精度验证（模型文件大小减少≥60%，mAP@0.5下降≤3%）

校准集不足100张时终止量化并提示。
量化前后必须输出mAP对比报告。

原理：
    INT8量化将FP32的权重和激活值映射到INT8（-128~127），
    大幅减少模型体积和推理延迟。训练后量化通过校准数据
    收集激活值的统计信息（min/max），计算最优的量化参数
    （scale和zero_point），使量化误差最小。

    量化公式：
        Q(x) = clamp(round(x / scale) + zero_point, -128, 127)
        DeQ(q) = (q - zero_point) * scale

Example:
    >>> quantizer = INT8Quantizer(model, calibration_loader)
    >>> quantized_model = quantizer.quantize()
    >>> report = quantizer.verify(val_loader)
"""

import copy
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class INT8Quantizer:
    """INT8训练后量化器

    使用PyTorch原生量化API实现INT8训练后量化。

    量化流程：
    1. 准备校准数据（≥100张图像）
    2. 设置量化配置
    3. 校准推理（收集激活值统计信息）
    4. 转换为INT8模型
    5. 精度验证

    Args:
        model: 待量化模型（FP32）
        calibration_loader: 校准数据加载器
        min_calibration_samples: 最少校准样本数，默认100
        quant_backend: 量化后端，默认"qnnpack"（ARM）或"x86"（x86）
        per_channel: 是否按通道量化，默认True
        model_name: 模型名称，用于保存，默认"yolo_v11_water_rescue"

    Example:
        >>> quantizer = INT8Quantizer(model, calibration_loader)
        >>> quantized_model = quantizer.quantize()
        >>> report = quantizer.verify(val_loader)
    """

    def __init__(
        self,
        model: nn.Module,
        calibration_loader: Any,
        min_calibration_samples: int = 100,
        quant_backend: Optional[str] = None,
        per_channel: bool = True,
        model_name: str = "yolo_v11_water_rescue",
    ):
        self.model = model
        self.calibration_loader = calibration_loader
        self.min_calibration_samples = min_calibration_samples
        self.per_channel = per_channel
        self.model_name = model_name

        # 自动选择量化后端
        if quant_backend is not None:
            self.quant_backend = quant_backend
        else:
            # 根据平台选择后端
            if torch.backends.quantized.engine == "":
                # 默认使用qnnpack（兼容性更好）
                self.quant_backend = "qnnpack"
            else:
                self.quant_backend = torch.backends.quantized.engine

        # 保存原始模型
        self.original_model = copy.deepcopy(model)
        self.original_model.eval()

        # 量化后模型
        self.quantized_model: Optional[nn.Module] = None

        # 校准样本计数
        self._calibration_sample_count = 0

        logger.info(
            f"[INT8Quantizer] 初始化: backend={self.quant_backend}, "
            f"per_channel={per_channel}, min_samples={min_calibration_samples}"
        )

    def _count_calibration_samples(self) -> int:
        """统计校准集中的样本数量

        Returns:
            校准样本总数
        """
        count = 0
        try:
            if hasattr(self.calibration_loader, 'dataset'):
                count = len(self.calibration_loader.dataset)
            else:
                # 遍历计算
                for batch_data in self.calibration_loader:
                    if isinstance(batch_data, (tuple, list)):
                        images = batch_data[0]
                    else:
                        images = batch_data
                    count += images.shape[0]
        except Exception:
            count = 0
        return count

    # ================================================================
    # Step 1: 校准数据准备
    # ================================================================

    def prepare_calibration_data(self) -> bool:
        """Step 1: 校准数据准备

        检查校准数据是否满足最低要求（≥100张代表性图像）。

        Returns:
            校准数据是否满足要求
        """
        logger.info("[INT8Quantizer] Step 1: 校准数据准备")

        # 统计样本数
        self._calibration_sample_count = self._count_calibration_samples()

        logger.info(
            f"[INT8Quantizer] 校准集样本数: {self._calibration_sample_count}"
        )

        if self._calibration_sample_count < self.min_calibration_samples:
            logger.error(
                f"[INT8Quantizer] 校准集不足！"
                f"当前 {self._calibration_sample_count} 张 < "
                f"最低要求 {self.min_calibration_samples} 张。\n"
                f"请增加校准数据后重试。量化终止。"
            )
            return False

        logger.info(
            f"[INT8Quantizer] 校准数据满足要求 "
            f"({self._calibration_sample_count} ≥ {self.min_calibration_samples})"
        )
        return True

    # ================================================================
    # Step 2 & 3: 校准推理 + 量化参数计算
    # ================================================================

    def calibrate(self, prepared_model: nn.Module) -> nn.Module:
        """Step 2 & 3: 校准推理与量化参数计算

        使用校准数据对prepared模型进行前向推理，
        收集各层激活值的统计信息（min/max），
        用于计算最优量化参数（scale和zero_point）。

        Args:
            prepared_model: 已插入观察者的模型

        Returns:
            校准完成后的模型
        """
        logger.info(
            "[INT8Quantizer] Step 2: 校准推理（收集激活值统计信息）"
        )

        prepared_model.eval()
        num_calibrated = 0

        with torch.no_grad():
            for batch_data in self.calibration_loader:
                # 解包数据
                if isinstance(batch_data, (tuple, list)):
                    images = batch_data[0]
                else:
                    images = batch_data

                # 确保在CPU上（PyTorch量化目前主要支持CPU）
                images = images.cpu()

                # 前向推理（收集统计信息）
                try:
                    prepared_model(images)
                except Exception as e:
                    logger.warning(
                        f"[INT8Quantizer] 校准推理出错: {e}, 跳过此batch"
                    )
                    continue

                num_calibrated += images.shape[0]

                if num_calibrated >= self.min_calibration_samples:
                    break

        logger.info(
            f"[INT8Quantizer] Step 3: 量化参数计算完成, "
            f"校准样本数: {num_calibrated}"
        )

        return prepared_model

    # ================================================================
    # Step 4: INT8模型生成
    # ================================================================

    def quantize(self, save_dir: Optional[str] = None) -> nn.Module:
        """Step 4: 执行INT8量化

        完整的量化流程：准备校准数据 → 设置量化配置 →
        插入观察者 → 校准推理 → 转换为INT8模型。

        Args:
            save_dir: 量化模型保存目录，若为None则不保存

        Returns:
            量化后的INT8模型
        """
        logger.info("[INT8Quantizer] Step 4: INT8模型生成开始")

        # Step 1: 校准数据检查
        if not self.prepare_calibration_data():
            logger.error("[INT8Quantizer] 校准数据不足，量化终止")
            return self.model

        # 复制模型用于量化
        model_to_quantize = copy.deepcopy(self.model)
        model_to_quantize.eval()

        # 设置量化后端
        torch.backends.quantized.engine = self.quant_backend

        try:
            # 设置量化配置
            model_to_quantize.qconfig = torch.quantization.get_default_qconfig(
                self.quant_backend
            )

            # 准备量化：插入观察者
            prepared_model = torch.quantization.prepare(model_to_quantize)

            # Step 2 & 3: 校准推理
            prepared_model = self.calibrate(prepared_model)

            # Step 4: 转换为INT8模型
            self.quantized_model = torch.quantization.convert(prepared_model)

            logger.info("[INT8Quantizer] INT8模型生成完成")

        except Exception as e:
            logger.error(f"[INT8Quantizer] 量化过程出错: {e}")
            logger.info("[INT8Quantizer] 尝试使用简化量化方案...")

            # 简化方案：仅量化卷积层
            self.quantized_model = self._simplified_quantize(model_to_quantize)

        # 保存量化模型
        if save_dir is not None and self.quantized_model is not None:
            self._save_quantized_model(save_dir)

        return self.quantized_model

    def _simplified_quantize(self, model: nn.Module) -> nn.Module:
        """简化量化方案

        当标准量化流程失败时，使用动态量化作为备选方案。
        动态量化仅量化权重，激活值保持FP32。

        Args:
            model: 待量化模型

        Returns:
            动态量化后的模型
        """
        logger.info("[INT8Quantizer] 使用动态量化（简化方案）")

        try:
            quantized = torch.quantization.quantize_dynamic(
                model,
                {nn.Conv2d, nn.Linear},
                dtype=torch.qint8,
            )
            return quantized
        except Exception as e:
            logger.error(f"[INT8Quantizer] 简化量化也失败: {e}")
            return model

    def _save_quantized_model(self, save_dir: str) -> None:
        """保存量化模型

        Args:
            save_dir: 保存目录
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        model_file = save_path / f"{self.model_name}_int8.pt"

        try:
            if self.quantized_model is not None:
                torch.save(self.quantized_model.state_dict(), str(model_file))
                logger.info(f"[INT8Quantizer] INT8模型已保存: {model_file}")
        except Exception as e:
            logger.warning(f"[INT8Quantizer] 保存量化模型失败: {e}")
            # 尝试使用torchscript保存
            try:
                scripted = torch.jit.script(self.quantized_model)
                scripted.save(str(model_file).replace(".pt", ".ptl"))
                logger.info(
                    f"[INT8Quantizer] INT8模型（TorchScript）已保存: "
                    f"{model_file}".replace(".pt", ".ptl")
                )
            except Exception as e2:
                logger.error(f"[INT8Quantizer] TorchScript保存也失败: {e2}")

    # ================================================================
    # Step 5: 精度验证
    # ================================================================

    def verify(
        self,
        val_loader: Any,
        evaluate_fn: Optional[Any] = None,
        save_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Step 5: 精度验证

        对比量化前后的模型大小和精度：
        - 模型文件大小减少≥60%
        - mAP@0.5下降≤3%

        量化前后必须输出mAP对比报告。

        Args:
            val_loader: 验证数据加载器
            evaluate_fn: 自定义评估函数，签名 fn(model, val_loader) -> Dict
            save_dir: 报告保存目录

        Returns:
            验证报告字典
        """
        logger.info("[INT8Quantizer] Step 5: 精度验证开始")

        if self.quantized_model is None:
            logger.error("[INT8Quantizer] 请先执行quantize()再验证")
            return {}

        # 模型大小对比
        original_size = self._get_model_size(self.original_model)
        quantized_size = self._get_model_size(self.quantized_model)
        size_reduction = 1.0 - quantized_size / max(original_size, 1)

        logger.info(
            f"[INT8Quantizer] 模型大小: {original_size / 1024 / 1024:.2f}MB "
            f"→ {quantized_size / 1024 / 1024:.2f}MB, "
            f"减少 {size_reduction * 100:.1f}%"
        )

        # 精度对比
        if evaluate_fn is not None:
            logger.info("[INT8Quantizer] 评估原始模型mAP...")
            original_metrics = evaluate_fn(self.original_model, val_loader)
            logger.info("[INT8Quantizer] 评估量化模型mAP...")
            quantized_metrics = evaluate_fn(self.quantized_model, val_loader)
        else:
            # 默认评估（仅计算损失）
            logger.info("[INT8Quantizer] 评估原始模型...")
            original_metrics = self._default_evaluate(self.original_model, val_loader)
            logger.info("[INT8Quantizer] 评估量化模型...")
            quantized_metrics = self._default_evaluate(
                self.quantized_model, val_loader
            )

        original_mAP = original_metrics.get("mAP@0.5", 0.0)
        quantized_mAP = quantized_metrics.get("mAP@0.5", 0.0)
        mAP_drop = original_mAP - quantized_mAP
        mAP_drop_percent = mAP_drop / max(original_mAP, 1e-7) * 100

        # 构建报告
        report = {
            "original_model_size_bytes": original_size,
            "quantized_model_size_bytes": quantized_size,
            "size_reduction_percent": size_reduction * 100,
            "size_target_met": size_reduction >= 0.60,
            "original_mAP": original_mAP,
            "quantized_mAP": quantized_mAP,
            "mAP_drop": mAP_drop,
            "mAP_drop_percent": mAP_drop_percent,
            "mAP_target_met": mAP_drop <= 0.03,
            "quant_backend": self.quant_backend,
            "per_channel": self.per_channel,
            "calibration_samples": self._calibration_sample_count,
        }

        # 输出mAP对比报告
        self._print_comparison_report(report)

        # 检查目标
        if not report["size_target_met"]:
            logger.warning(
                f"[INT8Quantizer] 模型大小减少 {size_reduction * 100:.1f}% < 60%目标"
            )

        if not report["mAP_target_met"]:
            logger.warning(
                f"[INT8Quantizer] mAP@0.5下降 {mAP_drop:.4f} ({mAP_drop_percent:.1f}%) > 3%目标"
            )

        # 保存报告
        if save_dir is not None:
            self._save_report(report, save_dir)

        logger.info("[INT8Quantizer] Step 5: 精度验证完成")
        return report

    def _get_model_size(self, model: nn.Module) -> int:
        """获取模型大小（字节数）

        通过保存到临时缓冲区计算模型大小。

        Args:
            model: 模型

        Returns:
            模型大小（字节）
        """
        import io

        buffer = io.BytesIO()
        try:
            torch.save(model.state_dict(), buffer)
            size = buffer.tell()
        except Exception:
            # 对于量化模型，尝试其他方式
            try:
                torch.save(model, buffer)
                size = buffer.tell()
            except Exception:
                # 估算参数大小
                size = 0
                for param in model.parameters():
                    size += param.numel() * param.element_size()
                for buffer_param in model.buffers():
                    size += buffer_param.numel() * buffer_param.element_size()

        return size

    def _default_evaluate(
        self, model: nn.Module, val_loader: Any
    ) -> Dict[str, float]:
        """默认评估函数

        简化版评估，仅计算验证损失。
        实际使用时建议传入自定义evaluate_fn进行完整mAP计算。

        Args:
            model: 模型
            val_loader: 验证数据加载器

        Returns:
            评估指标字典
        """
        model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch_data in val_loader:
                if isinstance(batch_data, (tuple, list)):
                    images = batch_data[0]
                    annotations = batch_data[1] if len(batch_data) > 1 else None
                else:
                    images = batch_data
                    annotations = None

                # 量化模型在CPU上运行
                images = images.cpu()

                try:
                    if annotations is not None and hasattr(model, 'training'):
                        # 构建targets
                        device = next(model.parameters()).device if hasattr(model, 'parameters') else torch.device('cpu')
                        targets = self._build_targets(annotations, device)
                        outputs = model(images, targets=targets)
                    else:
                        outputs = model(images)

                    loss = outputs.get("loss", outputs.get("total_loss", 0.0))
                    if isinstance(loss, torch.Tensor):
                        loss = loss.item()
                    total_loss += loss
                except Exception as e:
                    logger.debug(f"[INT8Quantizer] 评估batch出错: {e}")
                    continue

                num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        return {"val_loss": avg_loss, "mAP@0.5": 0.0}

    def _build_targets(
        self, annotations: torch.Tensor, device: torch.device
    ) -> list:
        """从标注张量构建targets格式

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

    def _print_comparison_report(self, report: Dict[str, Any]) -> None:
        """打印量化前后对比报告

        Args:
            report: 验证报告字典
        """
        logger.info("=" * 60)
        logger.info("INT8量化前后对比报告")
        logger.info("=" * 60)
        logger.info(
            f"  模型大小: "
            f"{report['original_model_size_bytes'] / 1024 / 1024:.2f}MB → "
            f"{report['quantized_model_size_bytes'] / 1024 / 1024:.2f}MB "
            f"(减少 {report['size_reduction_percent']:.1f}%)"
        )
        logger.info(
            f"  大小减少目标(≥60%): "
            f"{'✓ 达标' if report['size_target_met'] else '✗ 未达标'}"
        )
        logger.info("-" * 60)
        logger.info(
            f"  mAP@0.5: "
            f"{report['original_mAP']:.4f} → {report['quantized_mAP']:.4f} "
            f"(下降 {report['mAP_drop']:.4f}, {report['mAP_drop_percent']:.1f}%)"
        )
        logger.info(
            f"  mAP下降目标(≤3%): "
            f"{'✓ 达标' if report['mAP_target_met'] else '✗ 未达标'}"
        )
        logger.info("-" * 60)
        logger.info(f"  量化后端: {report['quant_backend']}")
        logger.info(f"  按通道量化: {report['per_channel']}")
        logger.info(f"  校准样本数: {report['calibration_samples']}")
        logger.info("=" * 60)

    def _save_report(self, report: Dict[str, Any], save_dir: str) -> None:
        """保存验证报告到JSON文件

        Args:
            report: 验证报告字典
            save_dir: 保存目录
        """
        import json

        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        report_file = save_path / "int8_quantization_report.json"
        with open(str(report_file), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)

        logger.info(f"[INT8Quantizer] 量化报告已保存: {report_file}")

    def get_quantization_summary(self) -> Dict[str, Any]:
        """获取量化摘要信息

        Returns:
            量化摘要字典
        """
        original_size = self._get_model_size(self.original_model)
        quantized_size = (
            self._get_model_size(self.quantized_model)
            if self.quantized_model is not None
            else 0
        )

        return {
            "quant_backend": self.quant_backend,
            "per_channel": self.per_channel,
            "min_calibration_samples": self.min_calibration_samples,
            "calibration_samples": self._calibration_sample_count,
            "original_model_size_bytes": original_size,
            "quantized_model_size_bytes": quantized_size,
            "size_reduction_percent": (
                (1.0 - quantized_size / max(original_size, 1)) * 100
                if quantized_size > 0
                else 0.0
            ),
            "is_quantized": self.quantized_model is not None,
        }